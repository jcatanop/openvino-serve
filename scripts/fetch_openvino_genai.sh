#!/usr/bin/env bash
# Descarga el paquete oficial de OpenVINO GenAI (runtime + GenAI + tokenizers, con headers y CMake config)
# en third_party/openvino_genai. Uso: scripts/fetch_openvino_genai.sh [version] [distro]
set -euo pipefail

ver="${1:-2026.4}"
distro="${2:-ubuntu26}"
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
