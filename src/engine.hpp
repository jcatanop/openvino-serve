#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>

#include "model_registry.hpp"

namespace ov::genai {
class LLMPipeline;
class VLMPipeline;
}

namespace ovs {

struct EngineConfig {
    std::string device = "CPU";
    std::string cache_dir;                          // cache de modelos compilados (acelera cargas en GPU)
    std::chrono::seconds default_keep_alive{300};   // igual que Ollama: 5 minutos
    size_t default_num_predict = 2048;
};

struct GenerateRequest {
    std::string model;
    bool chat = false;
    nlohmann::json messages = nlohmann::json::array();  // /api/chat
    std::string prompt;                                 // /api/generate
    std::string system;
    bool raw = false;                                   // sin plantilla de chat
    nlohmann::json options = nlohmann::json::object();  // opciones estilo Ollama
    std::optional<std::chrono::seconds> keep_alive;     // <0 = nunca descargar
};

struct GenerateResult {
    std::string text;
    std::string done_reason = "stop";
    size_t prompt_eval_count = 0;
    size_t eval_count = 0;
    int64_t load_duration = 0;         // ns
    int64_t prompt_eval_duration = 0;  // ns
    int64_t eval_duration = 0;         // ns
    int64_t total_duration = 0;        // ns
};

struct LoadedModelInfo {
    ModelInfo model;
    std::chrono::system_clock::time_point expires_at;
    bool never_expires = false;
};

class ModelNotFound : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Mantiene como maximo un modelo cargado (como Ollama con OLLAMA_MAX_LOADED_MODELS=1)
// y serializa las peticiones: LLMPipeline no es thread-safe.
class Engine {
public:
    // Recibe cada fragmento de texto generado; devolver false cancela la generacion.
    using ChunkCallback = std::function<bool(const std::string&)>;

    Engine(const ModelRegistry& registry, EngineConfig cfg);
    ~Engine();

    GenerateResult generate(const GenerateRequest& req, const ChunkCallback& on_chunk);

    // Carga (o descarga si keep_alive == 0) sin generar. Devuelve load_duration en ns.
    int64_t load_only(const std::string& model, std::optional<std::chrono::seconds> keep_alive);
    void unload(const std::string& model);

    std::optional<LoadedModelInfo> loaded() const;
    const EngineConfig& config() const { return cfg_; }

private:
    int64_t ensure_loaded(const ModelInfo& info);  // requiere mtx_
    std::filesystem::path gguf_link(const ModelInfo& info) const;
    void clear_model();  // requiere mtx_
    void touch(std::optional<std::chrono::seconds> keep_alive);  // requiere mtx_
    void reaper_loop();

    const ModelRegistry& registry_;
    EngineConfig cfg_;

    // mtx_ serializa carga/generacion; state_mtx_ protege current_ para que /api/ps no espere a generate().
    // Escrituras de current_ requieren ambos; lecturas bastan con cualquiera de los dos.
    mutable std::mutex mtx_;
    mutable std::mutex state_mtx_;
    std::unique_ptr<ov::genai::LLMPipeline> pipe_;  // modelos de texto
    std::unique_ptr<ov::genai::VLMPipeline> vlm_;   // modelos multimodales (por ahora solo texto)
    std::optional<LoadedModelInfo> current_;

    std::atomic<bool> stop_{false};
    std::condition_variable reaper_cv_;
    std::mutex reaper_mtx_;
    std::thread reaper_;
};

}  // namespace ovs
