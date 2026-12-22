"""SM89 research probe for Meta's fractional_q4 weights. Requires CPU PyTorch and nvcc."""

import ctypes as ct
import statistics
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

CHUNK = 256
MAX_WIDTH = 19968
MAX_ROWS = 202048
MIB = 1 << 20


class Device(ExitStack):
    """Keep all four shards resident. Only the packed projections compute on CUDA."""

    def __init__(self):
        super().__init__()
        with tempfile.TemporaryDirectory() as temp:
            library = Path(temp) / "packed.so"
            subprocess.run(
                [
                    "nvcc",
                    "-arch=sm_89",
                    "-O3",
                    "--shared",
                    "--cudart=shared",
                    "-Xcompiler=-fPIC",
                    str(Path(__file__).with_name("packed.cu")),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            self.lib = ct.CDLL(str(library))
        ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
        self.lib.cudaMalloc.argtypes = [ct.POINTER(ptr), size]
        self.lib.cudaMemcpy.argtypes = [ptr, ptr, size, integer]
        self.lib.cudaMemset.argtypes = [ptr, integer, size]
        self.lib.cudaMemGetInfo.argtypes = [ct.POINTER(size), ct.POINTER(size)]
        self.lib.cudaGetErrorString.restype = ct.c_char_p
        self.lib.cudaFree.argtypes = [ptr]
        self.lib.project.argtypes = [ptr] * 5 + [integer] * 3
        self.tensors = {}
        self.pointers = {}

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.cudaGetErrorString(status).decode())

    def available(self):
        free, total = ct.c_size_t(), ct.c_size_t()
        self.check(self.lib.cudaMemGetInfo(ct.byref(free), ct.byref(total)))
        return free.value

    def reserve(self, count, lifetime):
        address = ct.c_void_p()
        self.check(self.lib.cudaMalloc(ct.byref(address), count))
        lifetime.callback(lambda: self.check(self.lib.cudaFree(address)))
        return address.value

    def load(self, root):
        paths = [root / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
        if self.available() < sum(p.stat().st_size for p in paths) + 2 * 1024 * MIB:
            raise RuntimeError("Too little free VRAM for the four shards and scratch buffers")
        self.x = self.reserve(CHUNK * MAX_WIDTH, self)
        self.y = self.reserve(CHUNK * MAX_ROWS * 4, self)
        for path in paths:
            with safe_open(path, framework="pt", device="cpu") as shard:
                names = shard.keys()
                tensors = {key: shard.get_tensor(key) for key in names}
            # SafeTensors validates the offsets. Use the actual mapped tensors as copy sources.
            size = sum(t.nbytes for t in tensors.values())
            pos = self.reserve(size, self)
            for key, tensor in tensors.items():
                if not tensor.is_contiguous() or pos % 4:
                    raise ValueError(f"Unexpected layout for {key}")
                self.check(self.lib.cudaMemcpy(pos, tensor.data_ptr(), tensor.nbytes, 1))
                self.pointers[key] = pos
                pos += tensor.nbytes
            self.tensors.update(tensors)
        print(f"All four INT4 shards resident, {self.available() / MIB:,.1f} MiB free")

    def try_cache_allocation(self):
        # Local BF16 plus global groups of 32 with 16 packed bytes and 4 metadata bytes.
        size = 39 * 2048 * 1024 + 13 * 1048576 * 320
        if self.available() < size + 2048 * MIB:
            print("Skipping maximum cache allocation to leave room for other applications")
            return
        with ExitStack() as temporary:
            address = self.reserve(size, temporary)
            self.check(self.lib.cudaMemset(address, 0, size))
            self.check(self.lib.cudaDeviceSynchronize())
            print(f"Allocated and zeroed {size:,} KV bytes, {self.available() / MIB:,.1f} MiB free")
        # The text test uses the Transformers CPU cache.

    def benchmark(self, decoder, head):
        """Time one read of each matrix. The kernels share a synthetic INT8 input."""
        projections = [m for m in decoder.modules() if isinstance(m, PackedLinear)] + [head]
        if len(projections) != 417:
            raise ValueError("Expected 416 block projections and one output head")
        launches = [(*m.ptrs, self.x, self.y, 1, m.rows, m.width) for m in projections]
        traffic = sum(m.rows * (m.width // 2 + 4 * (m.width // 256)) for m in projections)
        x = torch.randint(-127, 128, (MAX_WIDTH,), dtype=torch.int8)
        self.check(self.lib.cudaMemcpy(self.x, x.data_ptr(), x.nbytes, 1))
        with ExitStack() as events:
            start, end = ct.c_void_p(), ct.c_void_p()
            for event in (start, end):
                self.check(self.lib.cudaEventCreate(ct.byref(event)))
                events.callback(self.lib.cudaEventDestroy, event)
            times = []
            for _ in range(26):
                self.check(self.lib.cudaEventRecord(start, None))
                for args in launches:
                    self.check(self.lib.project(*args))
                self.check(self.lib.cudaEventRecord(end, None))
                self.check(self.lib.cudaEventSynchronize(end))
                elapsed = ct.c_float()
                self.check(self.lib.cudaEventElapsedTime(ct.byref(elapsed), start, end))
                times.append(elapsed.value)
        median = statistics.median(times[5:])
        print(
            f"417 projections only, {traffic:,} weight bytes per pass, 21 timed passes, "
            f"median {median:.3f} ms, {traffic / (median * 1e6):.1f} GB/s effective"
        )


def unpack(codes):
    return torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)


def quantize(x):
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp(min=2**-24).half().float()
    codes = (x / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
    return codes, scale


class PackedLinear(torch.nn.Module):
    def __init__(self, device, module):
        super().__init__()
        self.device = device
        self.key = module + ".weight"
        names = [self.key + suffix for suffix in ("_packed", "_scale", "_offset")]
        self.ptrs = [device.pointers[key] for key in names]
        packed, scale, offset = (device.tensors[key] for key in names)
        self.rows, half_width = packed.shape
        self.width = 2 * half_width
        if not (
            0 < self.rows <= MAX_ROWS
            and 0 < self.width <= MAX_WIDTH
            and self.width % 256 == 0
            and packed.dtype == torch.uint8
            and scale.shape == offset.shape == (self.rows, self.width // 256)
            and scale.dtype == offset.dtype == torch.float16
        ):
            raise ValueError(f"Invalid packed matrix for {module}")

    def raw(self, x):
        if x.device.type != "cpu" or x.shape[-1] != self.width:
            raise ValueError(f"Unexpected input to {self.key}")
        codes, scale = quantize(x.reshape(-1, self.width))
        n = codes.shape[0]
        if not 1 <= n <= CHUNK:
            raise ValueError("Input exceeds the probe's scratch space")
        d = self.device
        y = torch.empty(n, self.rows, dtype=torch.float32, device="cpu")
        d.check(d.lib.cudaMemcpy(d.x, codes.data_ptr(), codes.nbytes, 1))
        d.check(d.lib.project(*self.ptrs, d.x, d.y, n, self.rows, self.width))
        d.check(d.lib.cudaMemcpy(y.data_ptr(), d.y, y.nbytes, 2))
        return y * scale

    def forward(self, x):
        return self.raw(x).bfloat16().reshape(*x.shape[:-1], self.rows)

    def compare(self):
        # Independently expand 32 rows in FP64 and check one zero and three random inputs.
        x = torch.randn(4, self.width, dtype=torch.bfloat16)
        x[0].zero_()
        ids = torch.linspace(0, self.rows - 1, steps=32).long()
        y = self.raw(x)[:, ids].double()
        tensors = self.device.tensors
        codes = unpack(tensors[self.key + "_packed"][ids]).double().reshape(len(ids), -1, 256)
        scale = tensors[self.key + "_scale"][ids].double().unsqueeze(-1)
        offset = tensors[self.key + "_offset"][ids].double().unsqueeze(-1)
        weights = ((codes + offset) * scale).flatten(1)
        q, a = quantize(x)
        expected = (q.double() * a.double()) @ weights.T
        torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-4)
        print(f"{self.key} max absolute difference {float((y - expected).abs().max()):.3g}")
