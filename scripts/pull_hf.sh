#!/usr/bin/env bash
# Descarga un modelo OpenVINO IR ya convertido desde Hugging Face a $OVS_MODELS/<nombre>
# (por defecto ~/.ov-serve/models, la misma carpeta que lee ov-serve).
# Uso: scripts/pull_hf.sh OpenVINO/Qwen2.5-Coder-7B-Instruct-int4-ov [nombre-local, p.ej. qwen2.5-coder:7b]
# Para repos privados/gated exporta HF_TOKEN.
set -euo pipefail

repo="${1:?uso: $0 <org/repo> [nombre-local]}"
name="${2:-$(basename "$repo" | tr '[:upper:]' '[:lower:]')}"
models="${OVS_MODELS:-$HOME/.ov-serve/models}"
dest="$models/$name"
# Se descarga en $models/.partial/<nombre> y se mueve al final: ov-serve nunca ve un modelo a medias.
work="$models/.partial/$name"
auth=()
[[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")

mkdir -p "$(dirname "$work")"
[[ -d "$dest" && ! -d "$work" ]] && mv "$dest" "$work"   # completar una descarga previa
mkdir -p "$work"
# "archivo tamaño" por linea; permite saltar los archivos ya completos (curl -C - falla con HTTP 416)
files=$(curl -fsSL "${auth[@]}" "https://huggingface.co/api/models/$repo?blobs=true" |
    python3 -c 'import json,sys
for s in json.load(sys.stdin)["siblings"]: print(s["rfilename"], s.get("size", 0))')

while read -r f size; do
    case "$f" in .gitattributes|README.md|*.png|*.jpg) continue ;; esac
    if [[ -f "$work/$f" && "$(stat -c %s "$work/$f")" == "$size" ]]; then continue; fi
    echo ">> $f"
    mkdir -p "$work/$(dirname "$f")"
    curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 -C - "${auth[@]}" -o "$work/$f" "https://huggingface.co/$repo/resolve/main/$f"
done <<< "$files"
mkdir -p "$(dirname "$dest")"
mv "$work" "$dest"
[[ "$name" == *:* ]] || name="$name:latest"
echo "Listo: $dest  (nombre en el servidor: $name)"
