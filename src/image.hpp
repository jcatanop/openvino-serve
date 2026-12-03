#pragma once

#include <openvino/runtime/tensor.hpp>
#include <stdexcept>
#include <string>

namespace ovs {

class InvalidImage : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Imagen en base64 (PNG, JPEG, BMP, GIF...; admite prefijo "data:image/...;base64,") -> tensor u8 RGB
// [1, alto, ancho, 3], el formato que espera VLMPipeline. Lanza InvalidImage si no se puede decodificar.
ov::Tensor decode_image_base64(const std::string& b64);

}  // namespace ovs
