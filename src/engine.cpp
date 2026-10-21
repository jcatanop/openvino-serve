#include "engine.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <deque>
#include <future>
#include <iostream>
#include <random>
#include <openvino/genai/continuous_batching_pipeline.hpp>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/rag/text_embedding_pipeline.hpp>
#include <openvino/genai/text_streamer.hpp>

#include "json_grammar.hpp"
#include "util.hpp"

using json = nlohmann::json;
using steady = std::chrono::steady_clock;

namespace ovs {

Engine::Engine(const ModelRegistry& registry, EngineConfig cfg) : registry_(registry), cfg_(std::move(cfg)) {
    reaper_ = std::thread([this] { reaper_loop(); });
}

Engine::~Engine() {
    stop_ = true;
    reaper_cv_.notify_all();
    if (reaper_.joinable()) reaper_.join();
}

// Descarga los modelos cuando vence su keep_alive (el de chat, solo si no hay peticiones en curso).
void Engine::reaper_loop() {
    std::unique_lock lk(reaper_mtx_);
    while (!stop_) {
        reaper_cv_.wait_for(lk, std::chrono::seconds(1));
        auto expired = [](const std::optional<LoadedModelInfo>& m) {
            return m && !m->never_expires && std::chrono::system_clock::now() >= m->expires_at;
        };
        {
            std::unique_lock sl(slot_mtx_);
            bool chat_expired;
            {
                std::lock_guard st(state_mtx_);
                chat_expired = expired(current_);
            }
            if (slot_ && active_ == 0 && !loading_ && chat_expired) {
                std::cerr << "[engine] keep_alive vencido, descargando " << current_->model.name << "\n";
                unload_chat(sl);
            }
        }
        // try_lock: si hay embeddings en curso el modelo esta en uso (y se renovara al terminar).
        if (std::unique_lock g(emb_mtx_, std::try_to_lock); g && expired(emb_current_)) {
            std::cerr << "[engine] keep_alive vencido, descargando " << emb_current_->model.name << "\n";
            clear_embedder();
        }
    }
}

void Engine::clear_embedder() {
    emb_.reset();
    emb_tok_.reset();
    std::lock_guard s(state_mtx_);
    emb_current_.reset();
}

// Pooling segun la arquitectura: los modelos decoder (Qwen3-Embedding, gte-Qwen...) usan el ultimo token
// con relleno a la izquierda; los encoder (BERT, XLM-R...) CLS o media si 1_Pooling/config.json lo dice.
static ov::genai::TextEmbeddingPipeline::Config embedding_config(const ModelInfo& info, size_t& max_len) {
    ov::genai::TextEmbeddingPipeline::Config c;
    c.normalize = true;
    json cfg;
    if (std::ifstream f(info.path / "config.json"); f) cfg = json::parse(f, nullptr, false);
    if (cfg.is_discarded() || !cfg.is_object()) cfg = json::object();
    const std::string type = cfg.value("model_type", "");
    const bool decoder = type.rfind("qwen", 0) == 0 || type.rfind("llama", 0) == 0 || type.rfind("mistral", 0) == 0 ||
                         type.rfind("gemma", 0) == 0;
    if (decoder) {
        c.pooling_type = ov::genai::TextEmbeddingPipeline::PoolingType::LAST_TOKEN;
        c.padding_side = "left";
    } else if (std::ifstream f(info.path / "1_Pooling" / "config.json"); f) {
        auto pool = json::parse(f, nullptr, false);
        if (!pool.is_discarded() && pool.value("pooling_mode_mean_tokens", false))
            c.pooling_type = ov::genai::TextEmbeddingPipeline::PoolingType::MEAN;
    }
    // Contexto del modelo, con tope para que una entrada enorme no se coma la RAM en CPU.
    max_len = cfg.value("max_position_embeddings", size_t{512});
    max_len = std::min<size_t>(max_len, 8192);
    c.max_length = max_len;
    return c;
}

int64_t Engine::ensure_embedder(const ModelInfo& info) {
    if (emb_current_ && emb_current_->model.name == info.name && emb_) return 0;
    clear_embedder();
    std::cerr << "[engine] cargando " << info.name << " (openvino, embedding) en " << cfg_.device << " desde "
              << info.path << "\n";
    auto t0 = steady::now();
    ov::AnyMap props;
    if (!cfg_.cache_dir.empty()) props[ov::cache_dir.name()] = cfg_.cache_dir;
    auto config = embedding_config(info, emb_max_len_);
    emb_ = std::make_unique<ov::genai::TextEmbeddingPipeline>(info.path, cfg_.device, config, props);
    emb_tok_ = std::make_unique<ov::genai::Tokenizer>(info.path);
    auto t1 = steady::now();
    std::cerr << "[engine] cargado en " << ns_between(t0, t1) / 1'000'000 << " ms\n";
    std::lock_guard s(state_mtx_);
    emb_current_ = LoadedModelInfo{info, {}, false};
    return ns_between(t0, t1);
}

// GenAI reconoce los GGUF por la extension; los blobs de Ollama no la tienen,
// asi que se enlazan como <cache_dir>/gguf/<digest>.gguf.
std::filesystem::path Engine::gguf_link(const ModelInfo& info) const {
    namespace fs = std::filesystem;
    if (info.format != ModelFormat::GGUF || info.path.extension() == ".gguf") return info.path;
    fs::path dir = fs::path(cfg_.cache_dir.empty() ? fs::temp_directory_path() : fs::path(cfg_.cache_dir)) / "gguf";
    fs::create_directories(dir);
    fs::path link = dir / (info.digest + ".gguf");
    std::error_code ec;
    if (!fs::exists(link, ec)) fs::create_symlink(info.path, link);
    return link;
}

// openvino_tokenizers (ByteFallback) toma cualquier token de 6 caracteres "<xxxx>" por un byte "<0xHH>" y lo
// decodifica como U+FFFD. Gemma 4 tiene tokens propios para <html>, <body>, </div>, <span>, <code>... y las webs
// que escribe salian con esas etiquetas rotas. Se detectan al cargar (forma sospechosa y decode con U+FFFD).
static std::unordered_map<int64_t, std::string> literal_tokens(ov::genai::Tokenizer tok) {
    static const std::string kReplacement = "\xEF\xBF\xBD";
    std::unordered_map<int64_t, std::string> out;
    std::vector<std::string> vocab;
    try {
        vocab = tok.get_vocab_vector();
    } catch (const std::exception&) {
        return out;  // sin detokenizador con vocabulario: nada que corregir
    }
    auto hex = [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; };
    for (size_t id = 0; id < vocab.size(); ++id) {
        const std::string& v = vocab[id];
        if (v.size() != 6 || v.front() != '<' || v.back() != '>') continue;
        if (v[1] == '0' && v[2] == 'x' && hex(v[3]) && hex(v[4])) continue;  // byte de verdad
        if (v.find(kReplacement) != std::string::npos) continue;
        auto text = tok.decode(std::vector<int64_t>{static_cast<int64_t>(id)}, ov::genai::skip_special_tokens(false));
        if (text.find(kReplacement) != std::string::npos) out[static_cast<int64_t>(id)] = v;
    }
    return out;
}

// TextStreamer que emite tal cual los tokens de literal_tokens: vacia lo pendiente, envia el texto del token y
// sigue con un TextStreamer nuevo (asi el decodificado incremental nunca ve esos tokens).
class LiteralTokenStreamer : public ov::genai::StreamerBase {
public:
    using Callback = std::function<ov::genai::StreamingStatus(std::string)>;
    LiteralTokenStreamer(ov::genai::Tokenizer tok, Callback cb, ov::AnyMap params,
                         const std::unordered_map<int64_t, std::string>& literals)
        : tok_(std::move(tok)), cb_(std::move(cb)), params_(std::move(params)), literals_(literals) {
        reset();
    }
    ov::genai::StreamingStatus write(int64_t token) override {
        auto it = literals_.find(token);
        if (it == literals_.end()) return inner_->write(token);
        inner_->end();
        reset();
        return cb_(it->second);
    }
    void end() override { inner_->end(); }

private:
    void reset() { inner_ = std::make_unique<ov::genai::TextStreamer>(tok_, cb_, params_); }
    ov::genai::Tokenizer tok_;
    Callback cb_;
    ov::AnyMap params_;
    const std::unordered_map<int64_t, std::string>& literals_;
    std::unique_ptr<ov::genai::TextStreamer> inner_;
};

// Modelo de chat cargado. Los IR (de texto o multimodales) usan ContinuousBatchingPipeline: un hilo propio llama a
// step() y cada peticion añade la suya (add_request) y lee sus tokens de su GenerationHandle, asi varias peticiones
// avanzan en el mismo paso (los pesos se leen una vez para todas: en CPU, 4 peticiones generan ~3.4 veces mas
// tokens por segundo que de una en una). Con prefix caching, reenviar una conversacion reutiliza lo ya calculado.
// Los GGUF usan LLMPipeline, de una peticion en una.
class ChatSlot {
public:
    ChatSlot(const ModelInfo& m, const EngineConfig& cfg, const std::filesystem::path& path)
        : info(m), seats_(std::max<size_t>(1, cfg.num_parallel)) {
        ov::AnyMap props;
        if (!cfg.cache_dir.empty()) props[ov::cache_dir.name()] = cfg.cache_dir;
        if (m.format == ModelFormat::OpenVINO_IR) {
            ov::genai::SchedulerConfig sc;
            sc.max_num_seqs = std::max<size_t>(1, cfg.num_parallel);
            sc.cache_size = cfg.kv_cache_gb;
            sc.enable_prefix_caching = true;
            sc.dynamic_split_fuse = true;
            cb_ = std::make_unique<ov::genai::ContinuousBatchingPipeline>(path, sc, cfg.device, props);
            tokenizer = cb_->get_tokenizer();
            base_config = cb_->get_config();
            stepper_ = std::thread([this] { loop(); });
        } else {
            llm_ = std::make_unique<ov::genai::LLMPipeline>(path, cfg.device, props);
            tokenizer = llm_->get_tokenizer();
            base_config = llm_->get_generation_config();
        }
        traits = analyze_template(tokenizer.get_chat_template());
        literal_tokens = ovs::literal_tokens(tokenizer);
    }
    ~ChatSlot() {
        {
            std::lock_guard lk(queue_mtx_);
            stop_ = true;
        }
        work_cv_.notify_all();
        if (stepper_.joinable()) stepper_.join();
        for (auto& p : queue_)  // peticiones que no llegaron a entrar
            p->handle.set_exception(std::make_exception_ptr(std::runtime_error("model unloaded")));
    }
    ChatSlot(const ChatSlot&) = delete;
    ChatSlot& operator=(const ChatSlot&) = delete;

    const ModelInfo info;
    ov::genai::Tokenizer tokenizer;
    TemplateTraits traits;
    std::unordered_map<int64_t, std::string> literal_tokens;
    ov::genai::GenerationConfig base_config;

    bool batched() const { return cb_ != nullptr; }
    bool broken() {
        std::lock_guard lk(step_mtx_);
        return !error_.empty();
    }

    // Continuous batching. Solo el hilo de step() toca la pipeline: la peticion se encola y ese hilo la añade
    // entre dos pasos (un VLM usa el mismo embedder en add_request y en step). Los modelos de texto reciben los
    // ids ya tokenizados (asi se cuentan y no se añade otro BOS a una plantilla que ya lo lleva); los multimodales,
    // el texto y las imagenes.
    ov::genai::GenerationHandle add_request(const ov::Tensor& ids, const std::string& prompt,
                                            const std::vector<ov::Tensor>& images,
                                            const ov::genai::GenerationConfig& cfg) {
        auto p = std::make_shared<Pending>(Pending{ids, prompt, images, cfg, {}});
        auto handle = p->handle.get_future();
        {
            std::lock_guard lk(queue_mtx_);
            if (stop_) throw std::runtime_error("model unloaded");
            queue_.push_back(p);
        }
        work_cv_.notify_one();
        return handle.get();  // relanza el error de add_request, si lo hubo
    }
    // Plaza para generar: como mucho --parallel peticiones a la vez (max_num_seqs de GenAI no las limita); el
    // resto espera aqui su turno, por orden de llegada.
    class Seat {
    public:
        explicit Seat(ChatSlot& s) : s_(s) {
            std::unique_lock lk(s_.seat_mtx_);
            const uint64_t ticket = s_.next_ticket_++;
            s_.seat_cv_.wait(lk, [&] { return s_.serving_ == ticket && s_.in_use_ < s_.seats_; });
            ++s_.serving_;
            ++s_.in_use_;
            s_.seat_cv_.notify_all();  // el siguiente en la cola puede entrar si queda plaza
        }
        ~Seat() {
            {
                std::lock_guard lk(s_.seat_mtx_);
                --s_.in_use_;
            }
            s_.seat_cv_.notify_all();
        }
        Seat(const Seat&) = delete;
        Seat& operator=(const Seat&) = delete;

    private:
        ChatSlot& s_;
    };

    // Espera a que termine un paso posterior a `seen` (o a que pase `timeout`) y devuelve el contador de pasos.
    // Usa su propio cerrojo, que el hilo de step() no tiene cogido mientras calcula.
    uint64_t wait_step(uint64_t seen, std::chrono::milliseconds timeout) {
        std::unique_lock lk(step_mtx_);
        step_cv_.wait_for(lk, timeout, [&] { return steps_ != seen || !error_.empty(); });
        if (!error_.empty()) throw std::runtime_error("generation failed: " + error_);
        return steps_;
    }

    // GGUF: una generacion a la vez.
    ov::genai::EncodedResults generate_serial(const ov::genai::TokenizedInputs& in, const ov::genai::GenerationConfig& cfg,
                                              const ov::genai::StreamerVariant& streamer) {
        std::lock_guard lk(serial_mtx_);
        return llm_->generate(in, cfg, streamer);
    }

private:
    struct Pending {
        ov::Tensor ids;
        std::string prompt;
        std::vector<ov::Tensor> images;
        ov::genai::GenerationConfig cfg;
        std::promise<ov::genai::GenerationHandle> handle;
    };

    void loop() {
        for (;;) {
            std::vector<std::shared_ptr<Pending>> incoming;
            {
                std::unique_lock lk(queue_mtx_);
                if (!stop_ && queue_.empty() && !cb_->has_non_finished_requests())
                    work_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                incoming.swap(queue_);
            }
            for (auto& p : incoming) {
                try {
                    const uint64_t id = next_id_++;
                    p->handle.set_value(info.vlm ? cb_->add_request(id, p->prompt, p->images, p->cfg)
                                                 : cb_->add_request(id, p->ids, p->cfg));
                } catch (...) {
                    p->handle.set_exception(std::current_exception());
                }
            }
            if (!cb_->has_non_finished_requests()) continue;
            try {
                cb_->step();
            } catch (const std::exception& e) {
                // Estado de la pipeline desconocido: las peticiones fallan y el modelo se recarga en la siguiente.
                {
                    std::lock_guard lk(step_mtx_);
                    error_ = e.what();
                }
                std::cerr << "[engine] step() fallo: " << e.what() << "\n";
                step_cv_.notify_all();
                std::unique_lock lk(queue_mtx_);
                for (auto& p : queue_) p->handle.set_exception(std::make_exception_ptr(std::runtime_error(e.what())));
                queue_.clear();
                work_cv_.wait(lk, [&] { return stop_; });
                return;
            }
            {
                std::lock_guard lk(step_mtx_);
                ++steps_;
            }
            step_cv_.notify_all();
        }
    }

    std::unique_ptr<ov::genai::ContinuousBatchingPipeline> cb_;  // solo la usa el hilo de step()
    std::unique_ptr<ov::genai::LLMPipeline> llm_;
    std::mutex serial_mtx_;  // LLMPipeline
    std::mutex queue_mtx_;   // queue_ y stop_
    std::condition_variable work_cv_;
    std::vector<std::shared_ptr<Pending>> queue_;
    bool stop_ = false;
    std::mutex step_mtx_;    // steps_ y error_
    std::condition_variable step_cv_;
    uint64_t steps_ = 0;
    std::string error_;
    uint64_t next_id_ = 0;   // solo el hilo de step()
    std::mutex seat_mtx_;    // plazas (Seat)
    std::condition_variable seat_cv_;
    const size_t seats_;
    size_t in_use_ = 0;
    uint64_t next_ticket_ = 0, serving_ = 0;
    std::thread stepper_;    // el ultimo: arranca con todo lo anterior ya construido
};

std::pair<std::shared_ptr<ChatSlot>, int64_t> Engine::acquire(const ModelInfo& info) {
    std::unique_lock lk(slot_mtx_);
    bool waiting = false;
    for (;;) {
        const bool same = slot_ && slot_->info.name == info.name && !slot_->broken();
        if (same && !loading_ && (waiting_swap_ == 0 || waiting)) {
            if (waiting) --waiting_swap_;
            ++active_;
            return {slot_, 0};
        }
        if (!same && active_ == 0 && !loading_) {
            if (waiting) --waiting_swap_;
            if (slot_) unload_chat(lk);  // un solo modelo de chat en memoria: se libera antes de cargar el otro
            loading_ = true;
            lk.unlock();
            std::cerr << "[engine] cargando " << info.name << " (" << format_name(info.format)
                      << (info.vlm ? ", vlm" : "") << (info.format == ModelFormat::OpenVINO_IR ? ", continuous batching x" + std::to_string(cfg_.num_parallel) : std::string()) << ") en " << cfg_.device << " desde " << info.path << "\n";
            auto t0 = steady::now();
            std::shared_ptr<ChatSlot> fresh;
            std::exception_ptr err;
            try {
                fresh = std::make_shared<ChatSlot>(info, cfg_, gguf_link(info));
            } catch (...) {
                err = std::current_exception();
            }
            const int64_t ns = ns_between(t0, steady::now());
            lk.lock();
            loading_ = false;
            slot_cv_.notify_all();
            if (err) std::rethrow_exception(err);
            if (!fresh->literal_tokens.empty())
                std::cerr << "[engine] " << fresh->literal_tokens.size()
                          << " tokens con forma de byte se emitiran como texto\n";
            std::cerr << "[engine] cargado en " << ns / 1'000'000 << " ms\n";
            slot_ = fresh;
            ++active_;
            {
                std::lock_guard st(state_mtx_);
                current_ = LoadedModelInfo{info, std::chrono::system_clock::now() + cfg_.default_keep_alive, false};
            }
            return {slot_, ns};
        }
        if (!same && !waiting) {
            waiting = true;
            ++waiting_swap_;
        }
        slot_cv_.wait(lk);
    }
}

void Engine::release(const std::shared_ptr<ChatSlot>& slot, std::optional<std::chrono::seconds> keep_alive) {
    std::unique_lock lk(slot_mtx_);
    --active_;
    if (slot == slot_) {
        const auto ka = keep_alive.value_or(cfg_.default_keep_alive);
        if (ka.count() == 0 && active_ == 0 && !loading_) {
            unload_chat(lk);
        } else {
            // keep_alive 0 con otras peticiones en curso: el reaper lo descarga cuando terminen.
            std::lock_guard st(state_mtx_);
            if (current_) {
                current_->never_expires = ka.count() < 0;
                current_->expires_at = std::chrono::system_clock::now() + std::max(ka, std::chrono::seconds(0));
            }
        }
    }
    slot_cv_.notify_all();
}

void Engine::unload_chat(std::unique_lock<std::mutex>& lk) {
    auto old = std::move(slot_);
    {
        std::lock_guard st(state_mtx_);
        current_.reset();
    }
    loading_ = true;  // nadie carga otro modelo mientras se libera este
    lk.unlock();
    old.reset();  // espera al hilo de step() y libera pesos y KV cache
    lk.lock();
    loading_ = false;
    slot_cv_.notify_all();
}

void Engine::touch_embedder(std::optional<std::chrono::seconds> keep_alive) {
    if (!emb_current_) return;
    auto ka = keep_alive.value_or(cfg_.default_keep_alive);
    if (ka.count() == 0) return clear_embedder();
    std::lock_guard s(state_mtx_);
    emb_current_->never_expires = ka.count() < 0;
    emb_current_->expires_at = std::chrono::system_clock::now() + ka;
}

static ov::genai::GenerationConfig make_config(ov::genai::GenerationConfig cfg, const json& o,
                                               size_t default_num_predict) {
    cfg.max_new_tokens = default_num_predict;
    if (auto it = o.find("num_predict"); it != o.end() && it->is_number_integer() && it->get<int64_t>() > 0)
        cfg.max_new_tokens = it->get<size_t>();
    if (auto it = o.find("temperature"); it != o.end() && it->is_number()) {
        cfg.temperature = it->get<float>();
        cfg.do_sample = cfg.temperature > 0.0f;
    }
    if (auto it = o.find("top_p"); it != o.end() && it->is_number()) cfg.top_p = it->get<float>();
    if (auto it = o.find("top_k"); it != o.end() && it->is_number_integer() && it->get<int64_t>() > 0)
        cfg.top_k = it->get<size_t>();
    if (auto it = o.find("min_p"); it != o.end() && it->is_number()) cfg.min_p = it->get<float>();
    if (auto it = o.find("repeat_penalty"); it != o.end() && it->is_number())
        cfg.repetition_penalty = it->get<float>();
    if (auto it = o.find("presence_penalty"); it != o.end() && it->is_number())
        cfg.presence_penalty = it->get<float>();
    if (auto it = o.find("frequency_penalty"); it != o.end() && it->is_number())
        cfg.frequency_penalty = it->get<float>();
    // GenAI usa rng_seed=0 fijo: con muestreo, la misma peticion daria siempre la misma respuesta (y el mismo
    // fallo en cada reintento). Ollama usa una semilla aleatoria salvo que se pida una con options.seed.
    if (auto it = o.find("seed"); it != o.end() && it->is_number_integer() && it->get<int64_t>() >= 0)
        cfg.rng_seed = it->get<size_t>();
    else cfg.rng_seed = std::random_device{}();
    if (auto it = o.find("stop"); it != o.end()) {
        if (it->is_string()) cfg.stop_strings.insert(it->get<std::string>());
        if (it->is_array())
            for (auto& s : *it)
                if (s.is_string()) cfg.stop_strings.insert(s.get<std::string>());
    }
    return cfg;
}

// Mensajes de Ollama -> ChatHistory de GenAI. Ademas de role/content se pasan:
//  - tool_calls del asistente, con arguments como objeto (lo exigen algunas plantillas),
//  - el nombre de la herramienta en los mensajes role:"tool" (Ollama usa tool_name; las plantillas, name).
//  - con mistral_ids, ids de 9 caracteres en las llamadas y en sus respuestas: la plantilla de Mistral los exige
//    y los clientes de Ollama no los mandan.
static ov::genai::ChatHistory to_history(const json& messages, const std::string& system, bool mistral_ids = false) {
    json msgs = json::array();
    bool has_system = false;
    size_t next_id = 0;
    std::deque<std::string> pending_ids;  // ids de llamadas aun sin respuesta, en orden
    for (auto& m : messages) {
        const json& c = m.contains("content") && !m["content"].is_null() ? m["content"] : json("");
        json out = {{"role", m.value("role", "user")}, {"content", c}};
        if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
            json calls = m["tool_calls"];
            for (auto& tc : calls) {
                if (!tc.contains("function")) continue;
                auto& fn = tc["function"];
                if (fn.contains("arguments") && fn["arguments"].is_string()) {
                    auto parsed = json::parse(fn["arguments"].get<std::string>(), nullptr, false);
                    fn["arguments"] = parsed.is_discarded() ? json::object() : parsed;
                }
                if (!tc.contains("type")) tc["type"] = "function";
                if (mistral_ids) {
                    if (!tc.contains("id") || !tc["id"].is_string() || tc["id"].get<std::string>().size() != 9) {
                        std::string n = std::to_string(++next_id);
                        tc["id"] = "call" + std::string(5 - std::min<size_t>(5, n.size()), '0') + n;
                    }
                    pending_ids.push_back(tc["id"]);
                }
            }
            out["tool_calls"] = calls;
        }
        for (const char* k : {"tool_name", "name"})
            if (m.contains(k) && m[k].is_string()) out["name"] = m[k];
        if (m.contains("tool_call_id")) out["tool_call_id"] = m["tool_call_id"];
        if (mistral_ids && out["role"] == "tool") {
            const bool valid = out.contains("tool_call_id") && out["tool_call_id"].is_string() &&
                               out["tool_call_id"].get<std::string>().size() == 9;
            if (!valid && !pending_ids.empty()) out["tool_call_id"] = pending_ids.front();
            if (!valid && pending_ids.empty()) out["tool_call_id"] = "call00000";
            if (!pending_ids.empty()) pending_ids.pop_front();
        }
        has_system |= out["role"] == "system";
        msgs.push_back(std::move(out));
    }
    if (!system.empty() && !has_system) msgs.insert(msgs.begin(), json{{"role", "system"}, {"content", system}});
    return ov::genai::ChatHistory(ov::genai::JsonContainer::from_json_string(msgs.dump()));
}

static bool has_format(const nlohmann::ordered_json& f) {
    return !f.is_null() && !(f.is_string() && f.get<std::string>().empty());
}

// format de Ollama: "json" (cualquier objeto JSON) o un esquema JSON. Se traduce a una gramatica EBNF propia
// (ver json_grammar.hpp) en lugar del modo json_schema de xgrammar, que admite espacios sin limite.
// Vacio si no hay format; Unsupported (400) si no es valido.
static std::string format_grammar(const nlohmann::ordered_json& format, const std::string& model) {
    if (!has_format(format)) return {};
    try {
        if (format.is_string() && format.get<std::string>() == "json") return json_object_ebnf();
        if (format.is_object()) return json_schema_to_ebnf(format);
        throw InvalidSchema("expected \"json\" or a JSON schema");
    } catch (const InvalidSchema& e) {
        throw Unsupported("invalid format for " + model + ": " + e.what());
    }
}

static void apply_format(ov::genai::GenerationConfig& cfg, const nlohmann::ordered_json& format,
                         const std::string& model) {
    std::string grammar = format_grammar(format, model);
    if (grammar.empty()) return;
    ov::genai::StructuredOutputConfig so;
    so.grammar = std::move(grammar);
    cfg.structured_output_config = so;
}

static bool uses_tools(const GenerateRequest& req) {
    return req.chat && req.tools.is_array() && !req.tools.empty();
}

static void check_traits(const GenerateRequest& req, const TemplateTraits& t) {
    if (uses_tools(req) && t.tools == ToolFormat::None) throw Unsupported(req.model + " does not support tools");
    if (req.think.value_or(false) && !t.thinking) throw Unsupported("\"" + req.model + "\" does not support thinking");
}

static bool has_images(const GenerateRequest& req) { return !req.images.empty() || !req.images_b64.empty(); }

ModelInfo Engine::validate(const GenerateRequest& req) const {
    auto info = registry_.find(req.model);
    if (!info) throw ModelNotFound("model '" + req.model + "' not found");
    if (info->embedding)
        throw Unsupported("\"" + req.model + "\" does not support " + (req.chat ? "chat" : "generate"));
    if (has_images(req) && !info->vlm) throw Unsupported(req.model + " does not support images");
    format_grammar(req.format, req.model);  // un format invalido es un 400, no un error a mitad del stream
    // Con la plantilla en disco se evita cargar un modelo en balde; los GGUF se comprueban al cargar.
    if (auto tpl = read_chat_template(*info); !tpl.empty()) check_traits(req, analyze_template(tpl));
    return *info;
}

// Prompt final: la plantilla de chat del modelo con mensajes, system, tools y enable_thinking (o el texto tal cual
// con raw).
static std::string build_prompt(const GenerateRequest& req, const ChatSlot& slot, bool use_tools) {
    if (!req.chat && req.raw) return req.prompt;
    const json msgs = req.chat ? req.messages : json::array({{{"role", "user"}, {"content", req.prompt}}});
    std::optional<ov::genai::JsonContainer> tools, extra;
    if (use_tools) tools = ov::genai::JsonContainer::from_json_string(req.tools.dump());
    if (req.think && slot.traits.thinking)
        extra = ov::genai::JsonContainer::from_json_string(json{{"enable_thinking", *req.think}}.dump());
    return slot.tokenizer.apply_chat_template(to_history(msgs, req.system, slot.traits.tools == ToolFormat::Mistral), true, {}, tools, extra);
}

GenerateResult Engine::generate(const GenerateRequest& req, const ChunkCallback& on_chunk) {
    const ModelInfo info = validate(req);
    const bool use_tools = uses_tools(req);

    auto t_start = steady::now();
    GenerateResult r;
    auto [slot, load_ns] = acquire(info);
    struct Release {  // release() tambien si algo lanza
        Engine* e;
        std::shared_ptr<ChatSlot> s;
        std::optional<std::chrono::seconds> ka;
        ~Release() { e->release(s, ka); }
    } release_guard{this, slot, req.keep_alive};
    r.load_duration = load_ns;
    check_traits(req, slot->traits);

    // La salida pasa por OutputParser: separa razonamiento y llamadas a herramientas del contenido.
    OutputParser parser(slot->traits, use_tools);
    if (use_tools) parser.set_tools(req.tools);
    const bool keep_thinking = req.think.value_or(true);
    auto emit = [&](const OutputParser::Delta& d) {
        StreamDelta sd;
        sd.content = d.content;
        if (keep_thinking) sd.thinking = d.thinking;
        sd.tool_calls = parser.take_new_tool_calls();
        r.text += sd.content;
        r.thinking += sd.thinking;
        if (sd.content.empty() && sd.thinking.empty() && sd.tool_calls.empty()) return true;
        return on_chunk(sd);
    };
    // OVS_LOG_RAW=1: registrar la salida tal cual la decodifica GenAI (con tokens especiales si se conservan),
    // para depurar el parseo de razonamiento y llamadas a herramientas.
    static const bool log_raw = [] {
        const char* v = std::getenv("OVS_LOG_RAW");
        return v && *v && std::string(v) != "0";
    }();
    std::string raw;
    std::function<ov::genai::StreamingStatus(std::string)> callback = [&](std::string chunk) {
        if (log_raw) raw += chunk;
        return emit(parser.feed(chunk)) ? ov::genai::StreamingStatus::RUNNING : ov::genai::StreamingStatus::STOP;
    };

    auto cfg = make_config(slot->base_config, req.options, cfg_.default_num_predict);
    apply_format(cfg, req.format, req.model);
    const std::string prompt = build_prompt(req, *slot, use_tools);
    // Si las marcas (<|tool_call>, <|channel>...) son tokens especiales hay que conservarlas al decodificar.
    ov::AnyMap detok;
    if (slot->traits.needs_special_tokens) detok = {ov::genai::skip_special_tokens(false)};
    std::shared_ptr<ov::genai::StreamerBase> streamer;
    if (!slot->literal_tokens.empty())
        streamer = std::make_shared<LiteralTokenStreamer>(slot->tokenizer, callback, detok, slot->literal_tokens);
    else streamer = std::make_shared<ov::genai::TextStreamer>(slot->tokenizer, callback, detok);
    // Con plantilla, sin tokens especiales añadidos (la plantilla ya lleva el BOS si hace falta); raw, con ellos.
    auto encoded = slot->tokenizer.encode(prompt, ov::genai::add_special_tokens(!req.chat && req.raw));
    r.prompt_eval_count = encoded.input_ids.get_size();

    if (slot->batched()) {
        ChatSlot::Seat seat(*slot);
        const auto t_add = steady::now();
        auto t_first = t_add;
        auto handle = slot->add_request(encoded.input_ids, prompt, req.images, cfg);
        bool stopped = false;
        auto drain = [&] {
            while (handle->can_read())
                for (auto& [idx, out] : handle->read()) {
                    for (int64_t tok : out.generated_ids) {
                        if (r.eval_count++ == 0) t_first = steady::now();
                        // El token de fin no es texto: conservando los especiales llegaria como "</s>" (Mistral).
                        if (cfg.stop_token_ids.count(tok)) continue;
                        // El cliente se fue (o pidio parar): se para la peticion; el resto sigue generando.
                        if (!stopped && streamer->write(tok) != ov::genai::StreamingStatus::RUNNING) {
                            stopped = true;
                            handle->stop();
                        }
                    }
                    if (out.finish_reason == ov::genai::GenerationFinishReason::LENGTH) r.done_reason = "length";
                }
        };
        // Se mira el estado antes de vaciar: si ya habia terminado, lo vaciado es todo lo que habia. La espera tiene
        // limite por si el ultimo paso termina entre la comprobacion y la espera.
        uint64_t seen = 0;
        for (;;) {
            const auto status = handle->get_status();
            drain();
            if (status != ov::genai::GenerationStatus::RUNNING) {
                if (status == ov::genai::GenerationStatus::IGNORED && !stopped)
                    throw std::runtime_error("the request did not fit in the KV cache (raise --kv-cache)");
                break;
            }
            seen = slot->wait_step(seen, std::chrono::milliseconds(50));
        }
        if (!stopped) streamer->end();
        const auto t_end = steady::now();
        r.prompt_eval_duration = ns_between(t_add, t_first);
        r.eval_duration = r.eval_count ? ns_between(t_first, t_end) : 0;
    } else {
        auto res = slot->generate_serial(ov::genai::TokenizedInputs{encoded.input_ids, encoded.attention_mask, std::nullopt}, cfg,
                                         streamer);
        if (!res.finish_reasons.empty() && res.finish_reasons[0] == ov::genai::GenerationFinishReason::LENGTH)
            r.done_reason = "length";
        auto& pm = res.perf_metrics;
        r.eval_count = pm.get_num_generated_tokens();
        const double ttft_ms = pm.get_ttft().mean;
        const double gen_ms = pm.get_generate_duration().mean;
        r.prompt_eval_duration = static_cast<int64_t>(ttft_ms * 1e6);
        r.eval_duration = static_cast<int64_t>(std::max(0.0, gen_ms - ttft_ms) * 1e6);
    }
    emit(parser.finish());
    r.tool_calls = parser.tool_calls();
    if (log_raw) std::cerr << "[engine] salida en crudo de " << req.model << ":\n" << raw << "\n[engine] fin\n";
    r.total_duration = ns_between(t_start, steady::now());
    return r;
}

EmbedResult Engine::embed(const EmbedRequest& req) {
    auto info = registry_.find(req.model);
    if (!info) throw ModelNotFound("model '" + req.model + "' not found");
    if (!info->embedding) throw Unsupported("\"" + req.model + "\" does not support embeddings");

    std::lock_guard g(emb_mtx_);
    auto t_start = steady::now();
    EmbedResult r;
    r.load_duration = ensure_embedder(*info);
    if (!req.input.empty()) {
        // Contar tokens (prompt_eval_count) y, sin truncate, rechazar lo que no cabe, como Ollama.
        for (auto& text : req.input) {
            auto ids = emb_tok_->encode(text).input_ids;
            size_t n = ids.get_shape().size() > 1 ? ids.get_shape()[1] : ids.get_size();
            if (!req.truncate && n > emb_max_len_) throw Unsupported("input length exceeds maximum context length");
            r.prompt_eval_count += std::min(n, emb_max_len_);
        }
        auto res = emb_->embed_documents(req.input);
        r.embeddings = std::get<std::vector<std::vector<float>>>(res);
        if (req.dimensions && *req.dimensions > 0)
            for (auto& v : r.embeddings) {
                if (v.size() > *req.dimensions) v.resize(*req.dimensions);
                double norm = 0;
                for (float x : v) norm += double(x) * x;
                if (norm > 0)
                    for (float& x : v) x = static_cast<float>(x / std::sqrt(norm));
            }
    }
    r.total_duration = ns_between(t_start, steady::now());
    touch_embedder(req.keep_alive);
    return r;
}

int64_t Engine::load_only(const std::string& model, std::optional<std::chrono::seconds> keep_alive) {
    auto info = registry_.find(model);
    if (!info) throw ModelNotFound("model '" + model + "' not found");
    if (info->embedding) {
        std::lock_guard g(emb_mtx_);
        if (keep_alive && keep_alive->count() == 0) {
            if (emb_current_ && emb_current_->model.name == info->name) clear_embedder();
            return 0;
        }
        auto ns = ensure_embedder(*info);
        touch_embedder(keep_alive);
        return ns;
    }
    if (keep_alive && keep_alive->count() == 0) {
        // Descargar: si hay peticiones en curso, en cuanto terminen (el reaper mira expires_at cada segundo).
        std::unique_lock lk(slot_mtx_);
        if (slot_ && slot_->info.name == info->name) {
            if (active_ == 0 && !loading_) {
                unload_chat(lk);
            } else {
                std::lock_guard st(state_mtx_);
                if (current_) current_->never_expires = false, current_->expires_at = std::chrono::system_clock::now();
            }
        }
        return 0;
    }
    auto [slot, ns] = acquire(*info);
    release(slot, keep_alive);
    return ns;
}

std::vector<LoadedModelInfo> Engine::loaded() const {
    std::lock_guard s(state_mtx_);
    std::vector<LoadedModelInfo> out;
    if (current_) out.push_back(*current_);
    if (emb_current_) out.push_back(*emb_current_);
    return out;
}

}  // namespace ovs
