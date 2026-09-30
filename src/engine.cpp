#include "engine.hpp"

#include <iostream>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/visual_language/pipeline.hpp>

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
        std::lock_guard g(mtx_);
        if (current_ && !current_->never_expires && std::chrono::system_clock::now() >= current_->expires_at) {
            std::cerr << "[engine] keep_alive vencido, descargando " << current_->model.name << "\n";
            clear_model();
        }
    }
}

void Engine::clear_model() {
    pipe_.reset();
    vlm_.reset();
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
    if (auto it = o.find("seed"); it != o.end() && it->is_number_integer()) cfg.rng_seed = it->get<size_t>();
    if (auto it = o.find("stop"); it != o.end()) {
        if (it->is_string()) cfg.stop_strings.insert(it->get<std::string>());
        if (it->is_array())
            for (auto& s : *it)
                if (s.is_string()) cfg.stop_strings.insert(s.get<std::string>());
    }
    return cfg;
}

// Ollama permite content como string; solo pasamos role/content (y tool_calls si existen) a la plantilla.
static ov::genai::ChatHistory to_history(const json& messages, const std::string& system) {
    json msgs = json::array();
    bool has_system = false;
    for (auto& m : messages) {
        json out = {{"role", m.value("role", "user")}, {"content", m.value("content", "")}};
        if (m.contains("tool_calls")) out["tool_calls"] = m["tool_calls"];
        has_system |= out["role"] == "system";
        msgs.push_back(std::move(out));
    }
    if (!system.empty() && !has_system) msgs.insert(msgs.begin(), json{{"role", "system"}, {"content", system}});
    return ov::genai::ChatHistory(ov::genai::JsonContainer::from_json_string(msgs.dump()));
}

GenerateResult Engine::generate(const GenerateRequest& req, const ChunkCallback& on_chunk) {
    auto info = registry_.find(req.model);
    if (!info) throw ModelNotFound("model '" + req.model + "' not found");

    std::lock_guard g(mtx_);
    auto t_start = steady::now();
    GenerateResult r;
    r.load_duration = ensure_loaded(*info);

    auto streamer = [&](std::string chunk) {
        return on_chunk(chunk) ? ov::genai::StreamingStatus::RUNNING : ov::genai::StreamingStatus::STOP;
    };
    // LLMPipeline y VLMPipeline comparten la forma de generate(); VLM recibe ademas la lista de imagenes.
    // Las metricas se leen aqui porque VLMDecodedResults redefine perf_metrics.
    auto run = [&](auto& p, auto&&... images) {
        auto cfg = make_config(p.get_generation_config(), req.options, cfg_.default_num_predict);
        auto res = [&] {
            if (req.chat) return p.generate(to_history(req.messages, req.system), images..., cfg, streamer);
            if (req.raw) {
                cfg.apply_chat_template = false;
                return p.generate(req.prompt, images..., cfg, streamer);
            }
            json msgs = json::array({{{"role", "user"}, {"content", req.prompt}}});
            return p.generate(to_history(msgs, req.system), images..., cfg, streamer);
        }();

        if (!res.texts.empty()) r.text = res.texts[0];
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
    if (vlm_) run(*vlm_, std::vector<ov::Tensor>{});
    else run(*pipe_);

    r.total_duration = ns_between(t_start, steady::now());

    touch(req.keep_alive);
    return r;
}

int64_t Engine::load_only(const std::string& model, std::optional<std::chrono::seconds> keep_alive) {
    auto info = registry_.find(model);
    if (!info) throw ModelNotFound("model '" + model + "' not found");
    std::lock_guard g(mtx_);
    if (keep_alive && keep_alive->count() == 0) {
        if (current_ && current_->model.name == info->name) clear_model();
        return 0;
    }
    auto ns = ensure_loaded(*info);
    touch(keep_alive);
    return ns;
}

void Engine::unload(const std::string& model) {
    std::lock_guard g(mtx_);
    if (current_ && current_->model.name == ModelRegistry::normalize(model)) clear_model();
}

std::optional<LoadedModelInfo> Engine::loaded() const {
    std::lock_guard s(state_mtx_);
    return current_;
}

}  // namespace ovs
