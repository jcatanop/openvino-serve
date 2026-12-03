#!/usr/bin/env bash
# Descarga el paquete oficial de OpenVINO GenAI (runtime + GenAI + tokenizers, con headers y CMake config)
# en third_party/openvino_genai. Uso: scripts/fetch_openvino_genai.sh [version] [distro]
#
# distro: ubuntu26, ubuntu24, ubuntu22, ubuntu20 o rhel8. Si no se indica, se elige el paquete mas nuevo que
# admite la glibc del sistema (el de ubuntu26 necesita glibc 2.43; Debian/Fedora/Arch... valen igual).
set -euo pipefail

ver="${1:-2026.4}"
distro="${2:-}"
if [[ -z "$distro" ]]; then
    glibc="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
    ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" == "$2" ]]; }
    if ge "$glibc" 2.43; then distro=ubuntu26
    elif ge "$glibc" 2.39; then distro=ubuntu24
    elif ge "$glibc" 2.35; then distro=ubuntu22
    elif ge "$glibc" 2.31; then distro=ubuntu20
    elif ge "$glibc" 2.28; then distro=rhel8
    else
        echo "glibc $glibc es demasiado antigua para OpenVINO GenAI $ver (minimo 2.28)" >&2
        exit 1
    fi
    echo "glibc $glibc: paquete $distro"
fi
pkg="openvino_genai_${distro}_${ver}.0.0_x86_64"
url="https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/${ver}/linux/${pkg}.tar.gz"
dir="$(cd "$(dirname "$0")/.." && pwd)/third_party"

mkdir -p "$dir" && cd "$dir"
if [[ ! -d "$pkg" ]]; then
    curl -fSLO "$url"
    curl -fsSLO "$url.sha256"
    sha256sum -c "$pkg.tar.gz.sha256"
    tar xzf "$pkg.tar.gz"
    rm -f "$pkg.tar.gz" "$pkg.tar.gz.sha256"
fi
ln -sfn "$pkg" openvino_genai
echo "OpenVINO GenAI en $dir/openvino_genai"
