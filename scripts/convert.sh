#!/usr/bin/env bash
# Convierte un modelo de Hugging Face a OpenVINO IR con optimum-intel y lo deja en
# $OVS_MODELS/<nombre> (por defecto ~/.ov-serve/models, la misma carpeta que lee ov-serve).
# Uso: scripts/convert.sh <org/repo> <nombre-ollama> [args extra de optimum-cli]
#   scripts/convert.sh Qwen/Qwen2.5-Coder-7B-Instruct qwen2.5-coder:7b
#
# - Corre dentro de un cgroup con MemoryMax (OVS_MEM_MAX, default 19G) y sin swap: si falta RAM el kernel
#   mata solo la conversion, no el resto del escritorio.
# - Por defecto cuantiza pesos a int4 (OVS_WEIGHT_FORMAT) con los parametros por defecto de optimum-intel.
# - Requiere el venv: uv venv .venv-convert && uv pip install "optimum-intel[openvino]" openvino==<runtime> ...
set -euo pipefail

repo="${1:?uso: $0 <org/repo> <nombre> [args optimum]}"
name="${2:?falta nombre}"
shift 2
root="$(cd "$(dirname "$0")/.." && pwd)"
models="${OVS_MODELS:-$HOME/.ov-serve/models}"
out="$models/$name"
tmp="$models/.tmp-$(echo "$name" | tr ':/' '__')"
log="$models/.logs/$(echo "$name" | tr ':/' '__').log"
mem="${OVS_MEM_MAX:-19G}"
fmt="${OVS_WEIGHT_FORMAT:-int4}"

export HF_HUB_CACHE="${HF_HUB_CACHE:-$models/.hf-cache}"
mkdir -p "$(dirname "$log")"
[[ -e "$out" ]] && { echo "ya existe: $out"; exit 0; }

echo ">> $repo -> $out  (weight-format=$fmt, MemoryMax=$mem)" | tee "$log"
rm -rf "$tmp"
set +e
systemd-run --user --wait --pipe --collect -p MemoryMax="$mem" -p MemorySwapMax=0 \
    -E HF_HUB_CACHE="$HF_HUB_CACHE" ${HF_TOKEN:+-E HF_TOKEN="$HF_TOKEN"} \
    "$root/.venv-convert/bin/optimum-cli" export openvino \
        --model "$repo" --cache_dir "$HF_HUB_CACHE" --weight-format "$fmt" "$@" "$tmp" >>"$log" 2>&1
rc=$?
set -e
grep -E "Memory peak|Service runtime|Finished with result" "$log" | sed 's/^\s*/   /' || true
if [[ $rc -ne 0 || ! -f "$tmp/openvino_model.xml" && ! -f "$tmp/openvino_language_model.xml" ]]; then
    echo "!! fallo (rc=$rc). Ultimas lineas de $log:"; tail -5 "$log"
    rm -rf "$tmp"
    exit 1
fi
mv "$tmp" "$out"
echo "OK: $out ($(du -sh "$out" | cut -f1))"
