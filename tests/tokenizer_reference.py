"""Offline randomized differential test against Hugging Face Tokenizers."""

import json
import os
import random
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

root = Path(os.getenv("GLIMMER_MODEL", Path.home() / "Models/meta-models/Muse-Glimmer-1.5-30B-INT4"))
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
rng = random.Random(42)
cases = [
    "",
    " ",
    "   hello  ",
    "The capital of France is",
    "\u0000\n",
    "\n\n\n",
    "a\r\r\n b",
    "é" * 300,
    "<|eot|><|start|>user<|message|>Hi",
    "👨‍👨‍👧‍👧",
    "Hello!!\r\n" * 500,
    (root / "chat_template.jinja").read_text(),
    (root / "README.md").read_text(),
]
characters = list("ABCDEF hello12\n\r\t()!?[]{}/_-'<>|•⁈我が家안녕하세요العَرَبِيَّةрусскийहिन्दी👋🧑🏿‍🔬") + [
    "\u00a0",
    "\u2028",
    "\u2029",
    "\u0085",
    "<|reserved_special_token_100|>",
    "<|eom|>",
    "'ve",
    " x",
    " 123",
]
cases += ["".join(rng.choices(characters, k=rng.randrange(250))) for _ in range(1000)]
# Check representative long messages on either side of the parallel split
# threshold. Include Unicode line boundaries and a case with no eligible cuts.
cases += [("A b'LL 00123 <|eot|>\r\n" * 10000)[:n] for n in (131071, 131072, 131073)]
cases += [
    "汉字。东京、서울！\n" * 6000,
    "Абзац\r\nالعَرَبِيَّة\n서울!\n/東京！\n" * 6000,
    "汉字。日本語、서울！" * 6000,
    "".join(rng.choices(characters + ["A b", "7 4", "\r\nTest", " xyz "], k=210000)),
    "Record 000100. We’ve checked 7 valves. A👋B <|eom|>\n" * 16500,
]
result = subprocess.run(
    ["build/glimmer-tokenizer", "json"],
    text=True,
    capture_output=True,
    check=True,
    input="".join(json.dumps(x) + "\n" for x in cases),
)
lines = result.stdout.splitlines()
assert len(lines) == len(cases)
for text, line in zip(cases, lines):
    expected = tok.encode(text, add_special_tokens=False).ids
    actual = json.loads(line)
    if expected != actual:
        raise ValueError((repr(text[:150]), expected[:25], actual[:25]))
print(len(cases), "tokenizer cases matched")
