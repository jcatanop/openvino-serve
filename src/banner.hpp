#pragma once

#include <string>
#include <vector>

#include "model_registry.hpp"

namespace ovs {

// "0.1.0 (commit abc1234)"
std::string version_string();

struct BannerInfo {
    std::string host;
    int port = 0;
    std::string device;
    std::string models_dir;
    bool ollama_enabled = false;
    bool ollama_store_exists = false;
    std::vector<std::string> available_devices;  // p.ej. {"CPU", "GPU"}
    std::vector<ModelInfo> models;
    size_t num_parallel = 1;
    size_t kv_cache_gb = 0;
};

// Mensaje de bienvenida (en ingles) con version, dispositivos, modelos y tips de uso.
void print_banner(const BannerInfo& info);

}  // namespace ovs
