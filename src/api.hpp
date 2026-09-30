#pragma once

#include <httplib.h>

#include "engine.hpp"
#include "model_registry.hpp"

namespace ovs {

// Registra en el servidor las rutas compatibles con Ollama (/api/*) y OpenAI (/v1/*).
void register_routes(httplib::Server& srv, const ModelRegistry& registry, Engine& engine);

}  // namespace ovs
