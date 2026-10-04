#!/usr/bin/env bash
# Compila ov-serve (Release) y lo instala con su runtime de OpenVINO, para ejecutarlo desde cualquier carpeta.
#
#   scripts/install.sh                       -> ~/.local (solo tu usuario; ~/.local/bin suele estar en el PATH)
#   scripts/install.sh --prefix /usr/local   -> todos los usuarios (pide sudo solo para copiar los archivos)
#   scripts/install.sh --pull                -> antes, git pull --ff-only (ultima version de la rama actual)
#   scripts/install.sh --npu                 -> incluye el plugin NPU (unos 160 MB mas)
#   scripts/install.sh --uninstall [--prefix ...]
#
# Instala <prefijo>/bin/ov-serve y <prefijo>/lib/ov-serve/ (OpenVINO GenAI, sin dependencias del repo).
# Los modelos no se tocan: cada usuario usa ~/.ov-serve/models (o OVS_MODELS / --models-dir).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
prefix="$HOME/.local"
pull=0
npu=OFF
uninstall=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) prefix="${2:?falta la ruta de --prefix}"; shift 2 ;;
        --pull) pull=1; shift ;;
        --npu) npu=ON; shift ;;
        --uninstall) uninstall=1; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "opcion desconocida: $1 (ver --help)" >&2; exit 2 ;;
    esac
done
prefix="$(realpath -m "$prefix")"
bin="$prefix/bin/ov-serve"
libdir="$prefix/lib/ov-serve"

# sudo solo si el prefijo no es escribible (p. ej. /usr/local).
sudo=()
if ! { mkdir -p "$prefix" 2>/dev/null && [[ -w "$prefix" ]]; }; then
    sudo=(sudo)
    echo ">> $prefix no es escribible por $USER: se usara sudo para copiar"
fi

if [[ $uninstall -eq 1 ]]; then
    "${sudo[@]}" rm -f "$bin"
    "${sudo[@]}" rm -rf "$libdir"
    echo "Desinstalado de $prefix (los modelos de ~/.ov-serve/models siguen ahi)."
    exit 0
fi

cd "$root"
if [[ $pull -eq 1 ]]; then
    echo ">> git pull --ff-only"
    git pull --ff-only
fi
[[ -d third_party/openvino_genai/runtime ]] || {
    echo "Falta OpenVINO GenAI en third_party/: ejecuta antes scripts/fetch_openvino_genai.sh" >&2
    exit 1
}

echo ">> compilando (Release)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOVS_INSTALL_NPU="$npu" >/dev/null
cmake --build build -j
new="$(build/ov-serve --version)"
old="$([[ -x "$bin" ]] && "$bin" --version 2>/dev/null || echo "(no instalado)")"

# Se borra lo anterior en vez de sobrescribir: un ov-serve en marcha conserva sus archivos abiertos (no da
# "Text file busy") y no quedan librerias de otra version de OpenVINO.
echo ">> instalando en $prefix"
"${sudo[@]}" rm -f "$bin"
"${sudo[@]}" rm -rf "$libdir"
"${sudo[@]}" cmake --install build --prefix "$prefix" >/dev/null
# cmake --install deja build/install_manifest.txt; con sudo seria de root y bloquearia la siguiente instalacion.
[[ ${#sudo[@]} -gt 0 ]] && sudo rm -f build/install_manifest.txt

echo
echo "Antes : $old"
echo "Ahora : $("$bin" --version)   ($bin)"
[[ "$("$bin" --version)" == "$new" ]] || { echo "!! el binario instalado no responde con la version compilada" >&2; exit 1; }

found="$(command -v ov-serve || true)"
if [[ -z "$found" ]]; then
    echo "Aviso: $prefix/bin no esta en el PATH. Anadelo, p. ej. en ~/.profile:"
    echo "  export PATH=\"$prefix/bin:\$PATH\""
elif [[ "$(realpath "$found")" != "$bin" ]]; then
    echo "Aviso: 'ov-serve' en el PATH es $found, no $bin (va antes en el PATH)."
fi
if pgrep -x ov-serve >/dev/null; then
    echo "Aviso: hay un ov-serve en marcha; sigue con la version anterior hasta que lo reinicies."
fi
models="${OVS_MODELS:-$HOME/.ov-serve/models}"
[[ -d "$models" ]] || echo "Aviso: $models no existe todavia (ahi busca ov-serve los modelos de este usuario)."
