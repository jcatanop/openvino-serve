#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <openvino/runtime/tensor.hpp>
#include <optional>
#include <vector>
#include <string>
#include <thread>
#include <unordered_map>

#include "model_registry.hpp"
#include "output_parser.hpp"

namespace ov::genai {
class TextEmbeddingPipeline;
class Tokenizer;
}

namespace ovs {

struct EngineConfig {
    std::string device = "CPU";
    std::string cache_dir;                          // cache de modelos compilados (acelera cargas en GPU)
    std::chrono::seconds default_keep_alive{300};   // igual que Ollama: 5 minutos
    size_t default_num_predict = 2048;
    size_t num_parallel = 4;  // peticiones que generan a la vez (como OLLAMA_NUM_PARALLEL); el resto espera
    // KV cache de continuous batching, en GB. Con tamano fijo, la prefix cache guarda varias conversaciones a la vez
    // (un agente que vuelve tras otra peticion no recalcula su prompt); 0 = crece segun haga falta, pero entonces
    // cada peticion nueva reutiliza los bloques de las anteriores y solo se aprovecha la ultima conversacion.
    size_t kv_cache_gb = 4;
};

struct GenerateRequest {
    std::string model;
    bool chat = false;
    nlohmann::json messages = nlohmann::json::array();  // /api/chat
    std::string prompt;                                 // /api/generate
    std::string system;
    bool raw = false;                                   // sin plantilla de chat
    nlohmann::json options = nlohmann::json::object();  // opciones estilo Ollama
    nlohmann::json tools = nlohmann::json::array();     // definiciones de herramientas (/api/chat)
    nlohmann::ordered_json format;                      // "json" o un esquema JSON; ordered: respeta el orden de las propiedades
    std::optional<bool> think;                          // razonamiento: activarlo/desactivarlo
    std::vector<std::string> images_b64;                // imagenes tal como llegan (base64 / data URL)
    std::vector<ov::Tensor> images;                     // ya decodificadas (RGB u8 [1,H,W,3]) para VLMPipeline
    std::optional<std::chrono::seconds> keep_alive;     // <0 = nunca descargar
};

struct GenerateResult {
    std::string text;                                   // contenido sin razonamiento ni llamadas
    std::string thinking;
    nlohmann::json tool_calls = nlohmann::json::array(); // [{"function":{"name":..,"arguments":{..}}}]
    std::string done_reason = "stop";
    size_t prompt_eval_count = 0;
    size_t eval_count = 0;
    int64_t load_duration = 0;         // ns
    int64_t prompt_eval_duration = 0;  // ns
    int64_t eval_duration = 0;         // ns
    int64_t total_duration = 0;        // ns
};

struct EmbedRequest {
    std::string model;
    std::vector<std::string> input;
    bool truncate = true;                           // false: error si una entrada no cabe en el contexto
    std::optional<size_t> dimensions;               // recortar (Matryoshka) y renormalizar
    std::optional<std::chrono::seconds> keep_alive;
};

struct EmbedResult {
    std::vector<std::vector<float>> embeddings;
    size_t prompt_eval_count = 0;
    int64_t load_duration = 0;   // ns
    int64_t total_duration = 0;  // ns
};

struct LoadedModelInfo {
    ModelInfo model;
    std::chrono::system_clock::time_point expires_at;
    bool never_expires = false;
};

class ModelNotFound : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// La peticion pide algo que el modelo no admite (tools, thinking...): la API responde 400.
class Unsupported : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Fragmento de salida en streaming: texto, razonamiento y llamadas a herramientas ya completas.
struct StreamDelta {
    std::string content;
    std::string thinking;
    nlohmann::json tool_calls = nlohmann::json::array();
};

class ChatSlot;  // modelo de chat cargado (engine.cpp)

// Mantiene como maximo un modelo de chat cargado (como Ollama con OLLAMA_MAX_LOADED_MODELS=1) mas uno de
// embeddings. Los modelos IR atienden varias peticiones a la vez (continuous batching); los GGUF, de una en una.
// Una peticion para otro modelo espera a que terminen las del modelo cargado y entonces se cambia.
class Engine {
public:
    // Recibe cada fragmento generado; devolver false cancela la generacion.
    using ChunkCallback = std::function<bool(const StreamDelta&)>;

    Engine(const ModelRegistry& registry, EngineConfig cfg);
    ~Engine();

    GenerateResult generate(const GenerateRequest& req, const ChunkCallback& on_chunk);

    // Comprueba modelo y capacidades sin cargarlo (ModelNotFound / Unsupported) y devuelve el modelo. Sirve
    // para responder 404/400 antes de empezar un stream; generate() vuelve a comprobarlo tras cargar.
    ModelInfo validate(const GenerateRequest& req) const;

    // Embeddings con el modelo de embeddings, que ocupa su propio hueco: puede estar cargado a la vez
    // que el de chat (un RAG no obliga a recargar el LLM) y tiene su propio keep_alive.
    EmbedResult embed(const EmbedRequest& req);

    // Carga (o descarga si keep_alive == 0) sin generar. Devuelve load_duration en ns.
    int64_t load_only(const std::string& model, std::optional<std::chrono::seconds> keep_alive);

    std::vector<LoadedModelInfo> loaded() const;
    const EngineConfig& config() const { return cfg_; }

private:
    // Reserva el modelo de chat para una peticion (cargandolo si hace falta) y devuelve el tiempo de carga en ns.
    // Cada acquire() va con su release(), que aplica el keep_alive de la peticion.
    std::pair<std::shared_ptr<ChatSlot>, int64_t> acquire(const ModelInfo& info);
    void release(const std::shared_ptr<ChatSlot>& slot, std::optional<std::chrono::seconds> keep_alive);
    // Descarga el modelo de chat (sin peticiones en curso). Requiere slot_mtx_ (lk), que suelta mientras libera.
    void unload_chat(std::unique_lock<std::mutex>& lk);
    int64_t ensure_embedder(const ModelInfo& info);  // requiere emb_mtx_
    void clear_embedder();                          // requiere emb_mtx_
    std::filesystem::path gguf_link(const ModelInfo& info) const;
    void touch_embedder(std::optional<std::chrono::seconds> keep_alive);  // requiere emb_mtx_
    void reaper_loop();

    const ModelRegistry& registry_;
    EngineConfig cfg_;

    // Hueco de chat: slot_mtx_ protege slot_, active_ (peticiones usandolo), loading_ (carga o descarga en curso,
    // fuera del cerrojo) y waiting_swap_ (peticiones que esperan para cambiar de modelo: mientras haya alguna, no
    // entran peticiones nuevas para el modelo cargado, asi no se quedan esperando para siempre).
    mutable std::mutex slot_mtx_;
    std::condition_variable slot_cv_;
    std::shared_ptr<ChatSlot> slot_;
    size_t active_ = 0;
    bool loading_ = false;
    size_t waiting_swap_ = 0;

    // state_mtx_ protege current_ y emb_current_ (lo que lista /api/ps) sin esperar a cargas ni generaciones.
    mutable std::mutex state_mtx_;
    std::optional<LoadedModelInfo> current_;

    // Hueco de embeddings: emb_mtx_ serializa carga/uso; emb_current_ se escribe con emb_mtx_ y state_mtx_.
    mutable std::mutex emb_mtx_;
    std::unique_ptr<ov::genai::TextEmbeddingPipeline> emb_;
    std::unique_ptr<ov::genai::Tokenizer> emb_tok_;  // para contar tokens y detectar entradas demasiado largas
    size_t emb_max_len_ = 0;
    std::optional<LoadedModelInfo> emb_current_;

    std::atomic<bool> stop_{false};
    std::condition_variable reaper_cv_;
    std::mutex reaper_mtx_;
    std::thread reaper_;
};

}  // namespace ovs
