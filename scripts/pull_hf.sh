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
files=$(curl -fsSL "${auth[@]}" "https://huggingface.co/api/models/$repo" |
    python3 -c 'import json,sys; print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))')

for f in $files; do
    case "$f" in .gitattributes|README.md|*.png|*.jpg) continue ;; esac
    echo ">> $f"
    mkdir -p "$dest/$(dirname "$f")"
    curl -fL --retry 3 -C - "${auth[@]}" -o "$dest/$f" "https://huggingface.co/$repo/resolve/main/$f"
done
echo "Listo: $dest  (nombre en el servidor: $name:latest)"
