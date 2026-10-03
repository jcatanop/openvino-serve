#include "engine.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/rag/text_embedding_pipeline.hpp>
#include <openvino/genai/text_streamer.hpp>
#include <openvino/genai/visual_language/pipeline.hpp>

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

// Descarga el modelo cuando vence su keep_alive.
void Engine::reaper_loop() {
    std::unique_lock lk(reaper_mtx_);
    while (!stop_) {
        reaper_cv_.wait_for(lk, std::chrono::seconds(1));
        auto expired = [](const std::optional<LoadedModelInfo>& m) {
            return m && !m->never_expires && std::chrono::system_clock::now() >= m->expires_at;
        };
        // try_lock: si hay una generacion en curso el modelo esta en uso (y se renovara al terminar); esperarla
        // aqui retrasaria tambien la descarga del otro hueco.
        if (std::unique_lock g(mtx_, std::try_to_lock); g && expired(current_)) {
            std::cerr << "[engine] keep_alive vencido, descargando " << current_->model.name << "\n";
            clear_model();
        }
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

void Engine::clear_model() {
    pipe_.reset();
    vlm_.reset();
    literal_tokens_.clear();
    std::lock_guard s(state_mtx_);
    current_.reset();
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

int64_t Engine::ensure_loaded(const ModelInfo& info) {
    if (current_ && current_->model.name == info.name && (pipe_ || vlm_)) return 0;

    clear_model();

    std::cerr << "[engine] cargando " << info.name << " (" << format_name(info.format) << (info.vlm ? ", vlm" : "") << ") en " << cfg_.device
              << " desde " << info.path << "\n";
    auto t0 = steady::now();
    ov::AnyMap props;
    if (!cfg_.cache_dir.empty()) props[ov::cache_dir.name()] = cfg_.cache_dir;
    if (info.vlm) vlm_ = std::make_unique<ov::genai::VLMPipeline>(info.path, cfg_.device, props);
    else pipe_ = std::make_unique<ov::genai::LLMPipeline>(gguf_link(info), cfg_.device, props);
    auto t1 = steady::now();
    auto tokenizer = vlm_ ? vlm_->get_tokenizer() : pipe_->get_tokenizer();
    traits_ = analyze_template(tokenizer.get_chat_template());
    literal_tokens_ = literal_tokens(tokenizer);
    if (!literal_tokens_.empty())
        std::cerr << "[engine] " << literal_tokens_.size() << " tokens con forma de byte se emitiran como texto\n";
    std::cerr << "[engine] cargado en " << ns_between(t0, t1) / 1'000'000 << " ms\n";

    std::lock_guard s(state_mtx_);
    current_ = LoadedModelInfo{info, {}, false};
    return ns_between(t0, t1);
}

void Engine::touch(std::optional<std::chrono::seconds> keep_alive) {
    if (!current_) return;
    auto ka = keep_alive.value_or(cfg_.default_keep_alive);
    if (ka.count() == 0) return clear_model();
    std::lock_guard s(state_mtx_);
    current_->never_expires = ka.count() < 0;
    current_->expires_at = std::chrono::system_clock::now() + ka;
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
static ov::genai::ChatHistory to_history(const json& messages, const std::string& system) {
    json msgs = json::array();
    bool has_system = false;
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
            }
            out["tool_calls"] = calls;
        }
        for (const char* k : {"tool_name", "name"})
            if (m.contains(k) && m[k].is_string()) out["name"] = m[k];
        if (m.contains("tool_call_id")) out["tool_call_id"] = m["tool_call_id"];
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

GenerateResult Engine::generate(const GenerateRequest& req, const ChunkCallback& on_chunk) {
    const ModelInfo info = validate(req);
    const bool use_tools = uses_tools(req);

    std::lock_guard g(mtx_);
    auto t_start = steady::now();
    GenerateResult r;
    r.load_duration = ensure_loaded(info);
    check_traits(req, traits_);

    // La salida pasa por OutputParser: separa razonamiento y llamadas a herramientas del contenido.
    OutputParser parser(traits_, use_tools);
    if (use_tools) {
        std::vector<std::string> names;
        for (auto& t : req.tools)
            if (t.contains("function") && t["function"].contains("name")) names.push_back(t["function"]["name"]);
        parser.set_tool_names(std::move(names));
    }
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
    auto callback = [&](std::string chunk) {
        if (log_raw) raw += chunk;
        return emit(parser.feed(chunk)) ? ov::genai::StreamingStatus::RUNNING : ov::genai::StreamingStatus::STOP;
    };

    // LLMPipeline y VLMPipeline comparten la forma de generate(); VLM recibe ademas la lista de imagenes.
    // Las metricas se leen aqui porque VLMDecodedResults redefine perf_metrics.
    auto run = [&](auto& p, auto&&... images) {
        auto cfg = make_config(p.get_generation_config(), req.options, cfg_.default_num_predict);
        apply_format(cfg, req.format, req.model);
        // Si las marcas (<|tool_call>, <|channel>...) son tokens especiales hay que conservarlas al decodificar.
        ov::genai::StreamerVariant streamer;
        ov::AnyMap detok;
        if (traits_.needs_special_tokens) detok = {ov::genai::skip_special_tokens(false)};
        if (!literal_tokens_.empty())
            streamer = std::make_shared<LiteralTokenStreamer>(p.get_tokenizer(), callback, detok, literal_tokens_);
        else if (traits_.needs_special_tokens)
            streamer = std::make_shared<ov::genai::TextStreamer>(p.get_tokenizer(), callback, detok);
        else streamer = std::function<ov::genai::StreamingStatus(std::string)>(callback);

        auto chat_history = [&](const json& msgs) {
            auto h = to_history(msgs, req.system);
            if (use_tools) h.set_tools(ov::genai::JsonContainer::from_json_string(req.tools.dump()));
            if (req.think && traits_.thinking)
                h.set_extra_context(ov::genai::JsonContainer::from_json_string(
                    json{{"enable_thinking", *req.think}}.dump()));
            return h;
        };
        auto res = [&] {
            if (req.chat) return p.generate(chat_history(req.messages), images..., cfg, streamer);
            if (req.raw) {
                cfg.apply_chat_template = false;
                return p.generate(req.prompt, images..., cfg, streamer);
            }
            json msgs = json::array({{{"role", "user"}, {"content", req.prompt}}});
            return p.generate(chat_history(msgs), images..., cfg, streamer);
        }();

        if (!res.finish_reasons.empty() && res.finish_reasons[0] == ov::genai::GenerationFinishReason::LENGTH)
            r.done_reason = "length";
        auto& pm = res.perf_metrics;
        r.prompt_eval_count = pm.get_num_input_tokens();
        r.eval_count = pm.get_num_generated_tokens();
        const double ttft_ms = pm.get_ttft().mean;
        const double gen_ms = pm.get_generate_duration().mean;
        r.prompt_eval_duration = static_cast<int64_t>(ttft_ms * 1e6);
        r.eval_duration = static_cast<int64_t>(std::max(0.0, gen_ms - ttft_ms) * 1e6);
    };
    if (vlm_) run(*vlm_, req.images);
    else run(*pipe_);
    emit(parser.finish());
    r.tool_calls = parser.tool_calls();
    if (log_raw) std::cerr << "[engine] salida en crudo de " << req.model << ":\n" << raw << "\n[engine] fin\n";

    r.total_duration = ns_between(t_start, steady::now());

    touch(req.keep_alive);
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
    std::lock_guard g(mtx_);
    if (keep_alive && keep_alive->count() == 0) {
        if (current_ && current_->model.name == info->name) clear_model();
        return 0;
    }
    auto ns = ensure_loaded(*info);
    touch(keep_alive);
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
