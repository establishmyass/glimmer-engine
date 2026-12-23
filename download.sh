#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
format=safetensors
org=meta-models
model=Muse-Glimmer-1.5-30B
filter=''
case "${1:-int4}" in
  bf16)
    rev=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
    sums=reference/SHA256SUMS
    ;;
  int4)
    model+=-INT4
    rev=a40eef960bfbb0afd41ced4ba1fc168f46d968bf
    sums=reference/INT4.SHA256SUMS
    ;;
  assistant)
    model+=-INT4-assistant
    rev=1966a87abdb368b106ae19d1382667ecf6d0b928
    sums=reference/ASSISTANT.SHA256SUMS
    ;;
  gguf|gguf-text|gguf-vision|gguf-assistant)
    format=gguf
    org=nokeepai
    model=Muse-Glimmer-1.5-30B-Unbound-GGUF
    rev=219744f11c812a6c6db5e3afa82ae05d25859f98
    sums=reference/GGUF.SHA256SUMS
    case "$1" in
      gguf-text) filter='Muse-Glimmer-1.5-30B-Unbound-INT4-Q4_K.gguf' ;;
      gguf-vision) filter='mmproj-Muse-Glimmer-1.5-30B-INT4.gguf' ;;
      gguf-assistant) filter='dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf' ;;
    esac
    ;;
  *) echo "Usage: $0 [int4|bf16|assistant|gguf|gguf-text|gguf-vision|gguf-assistant]" >&2; exit 2 ;;
esac
if [[ "$format" == gguf ]]; then
  dest="${MODEL_ROOT:-$HOME/Models}/GGUF/$org/$model"
else
  dest="${MODEL_ROOT:-$HOME/Models}/$org/$model"
fi
mkdir -p "$dest"
exec 9>"$dest/.download.lock"
flock -n 9 || { echo "Download already in progress" >&2; exit 1; }
url="https://huggingface.co/$org/$model/resolve/$rev"
fetch() {
    local file="$1" hash="$2" path="$dest/$1"
    echo "$file"
    if [[ -e "$path" ]]; then
        if ! echo "$hash  $path" | sha256sum -c --status; then
            echo "Existing $path has a different checksum. Move it aside before retrying." >&2
            exit 1
        fi
        return
    fi
    local opts=()
    if [[ -s "$path.part" ]]; then
        if echo "$hash  $path.part" | sha256sum -c --status; then
            mv -- "$path.part" "$path"
            return
        fi
        opts+=(-C -)
    fi
    curl --proto '=https' --proto-redir '=https' --fail --location --show-error --progress-bar --retry 3 \
        --connect-timeout 20 --speed-limit 1024 --speed-time 120 "${opts[@]}" \
        --output "$path.part" "$url/$file"
    test -s "$path.part"
    echo "$hash  $path.part" | sha256sum -c --status || {
        echo "Checksum failed. Move $path.part aside before retrying." >&2; exit 1; }
    mv -- "$path.part" "$path"
}
echo "Downloading $org/$model at $rev to $dest"
downloaded=()
while read -r hash file; do
    [[ -z "$hash" ]] && continue
    if [[ -n "$filter" && "$file" != "$filter" ]]; then continue; fi
    fetch "$file" "$hash"
    downloaded+=("$file")
done < "$sums"
if [[ "$format" == gguf ]]; then
  python3 - "$dest" "${downloaded[@]}" <<'PY'
import pathlib, struct, sys
root = pathlib.Path(sys.argv[1])
for name in sys.argv[2:]:
    with open(root / name, 'rb') as f:
        hdr = f.read(8)
    if len(hdr) < 8 or hdr[:4] != b'GGUF':
        raise SystemExit(f'Invalid GGUF magic in {name}')
    ver = struct.unpack('<I', hdr[4:8])[0]
    if ver not in (2, 3):
        raise SystemExit(f'Unsupported GGUF version {ver} in {name}')
PY
else
  python3 - "$dest" "$sums" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
index = json.loads((root/'model.safetensors.index.json').read_bytes())
shards = {line.split()[1] for line in pathlib.Path(sys.argv[2]).read_text().splitlines() if line.endswith('.safetensors')}
if set(index['weight_map'].values()) != shards:
    raise SystemExit('Unexpected shard list in index')
for name in (['config', 'packed_quant_config'] if root.name.endswith('-assistant') else ['config', 'generation_config', 'processor_config', 'tokenizer', 'tokenizer_config']):
    json.loads((root/(name+'.json')).read_bytes())
PY
fi
printf '%s\n' "$rev" > "$dest/.revision"
echo "Verified all repository files for $org/$model in $dest"
