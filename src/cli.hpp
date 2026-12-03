#pragma once

#include <string>
#include <vector>

#include "model_registry.hpp"

namespace ovs {

// Comandos que trabajan directamente sobre la carpeta de modelos, sin servidor (y sin Ollama).
// Devuelven el codigo de salida del proceso.

// `ov-serve list`: como `ollama list` (nombre, id, tamano, fecha) mas las capacidades de cada modelo.
int list_command(const ModelRegistry& registry);

// `ov-serve rm <modelo>...`: como `ollama rm`, borra los modelos de la carpeta de modelos.
int rm_command(const ModelRegistry& registry, const std::vector<std::string>& names);

}  // namespace ovs
