#!/usr/bin/env bash
# Descarga un modelo OpenVINO IR ya convertido desde Hugging Face a models/<nombre>.
# Uso: scripts/pull_hf.sh OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov [nombre-local]
# Para repos privados/gated exporta HF_TOKEN.
set -euo pipefail

repo="${1:?uso: $0 <org/repo> [nombre-local]}"
name="${2:-$(basename "$repo" | tr '[:upper:]' '[:lower:]')}"
dest="$(dirname "$0")/../models/$name"
auth=()
[[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")

mkdir -p "$dest"
# "archivo tamaño" por linea; permite saltar los archivos ya completos (curl -C - falla con HTTP 416)
files=$(curl -fsSL "${auth[@]}" "https://huggingface.co/api/models/$repo?blobs=true" |
    python3 -c 'import json,sys
for s in json.load(sys.stdin)["siblings"]: print(s["rfilename"], s.get("size", 0))')

while read -r f size; do
    case "$f" in .gitattributes|README.md|*.png|*.jpg) continue ;; esac
    if [[ -f "$dest/$f" && "$(stat -c %s "$dest/$f")" == "$size" ]]; then continue; fi
    echo ">> $f"
    mkdir -p "$dest/$(dirname "$f")"
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 -C - "${auth[@]}" -o "$dest/$f" "https://huggingface.co/$repo/resolve/main/$f"
done <<< "$files"
[[ "$name" == *:* ]] || name="$name:latest"
echo "Listo: $dest  (nombre en el servidor: $name)"
