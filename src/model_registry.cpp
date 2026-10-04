#include "model_registry.hpp"

#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "output_parser.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace ovs {

const char* format_name(ModelFormat f) { return f == ModelFormat::GGUF ? "gguf" : "openvino"; }

// chat_template puede ser una cadena o una lista [{"name":"default","template":...}, ...].
static std::string template_from(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string first;
        for (auto& t : v) {
            if (!t.is_object() || !t.contains("template") || !t["template"].is_string()) continue;
            if (first.empty()) first = t["template"];
            if (t.value("name", "") == "default") return t["template"];
        }
        return first;
    }
    return {};
}

// Recorre los <layer type="Const"> de un .xml de OpenVINO y acumula elementos por tipo.
// Se ignoran indices/formas (i32/i64) y las escalas y puntos cero de la cuantizacion.
static void count_weights(const fs::path& xml, std::map<std::string, uint64_t>& by_type) {
    std::ifstream f(xml, std::ios::binary);
    if (!f) return;
    std::string x((std::istreambuf_iterator<char>(f)), {});
    auto attr = [&](size_t from, size_t to, const char* name) -> std::string {
        std::string key = std::string(" ") + name + "=\"";
        size_t p = x.find(key, from);
        if (p == std::string::npos || p > to) return {};
        p += key.size();
        return x.substr(p, x.find('"', p) - p);
    };
    for (size_t p = x.find("type=\"Const\""); p != std::string::npos; p = x.find("type=\"Const\"", p + 1)) {
        size_t layer = x.rfind("<layer ", p);
        size_t data = x.find("<data ", p);
        if (layer == std::string::npos || data == std::string::npos) continue;
        size_t data_end = x.find('>', data);
        std::string name = attr(layer, p, "name");
        std::string type = attr(data, data_end, "element_type");
        if (type == "i64" || type == "i32" || type == "boolean" || name.find("/scale") != std::string::npos ||
            name.find("/zero_point") != std::string::npos)
            continue;
        uint64_t n = 1;
        std::string shape = attr(data, data_end, "shape");
        for (size_t a = 0; !shape.empty() && a <= shape.size();) {
            size_t b = shape.find(',', a);
            if (b == std::string::npos) b = shape.size();
            n *= std::strtoull(shape.c_str() + a, nullptr, 10);
            a = b + 1;
        }
        by_type[type] += n;
    }
}

static std::string human_count(uint64_t n) {
    char buf[32];
    if (n >= 1'000'000'000) std::snprintf(buf, sizeof(buf), "%.1fB", n / 1e9);
    else if (n >= 1'000'000) std::snprintf(buf, sizeof(buf), "%.2fM", n / 1e6);
    else std::snprintf(buf, sizeof(buf), "%.2fK", n / 1e3);
    return buf;
}

WeightsInfo weights_info(const ModelInfo& m) {
    if (m.format != ModelFormat::OpenVINO_IR) return {};
    static std::mutex mtx;
    static std::map<std::pair<std::string, fs::file_time_type>, WeightsInfo> cache;
    auto key = std::make_pair(m.path.string(), m.modified);
    {
        std::lock_guard g(mtx);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    std::map<std::string, uint64_t> by_type;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(m.path, ec)) {
        auto fname = e.path().filename().string();
        if (e.path().extension() == ".xml" && fname.rfind("openvino_", 0) == 0 &&
            fname.find("tokenizer") == std::string::npos)
            count_weights(e.path(), by_type);
    }
    WeightsInfo w;
    uint64_t best = 0;
    for (auto& [type, n] : by_type) {
        w.parameter_count += n;
        if (n > best) best = n, w.quantization_level = type;
    }
    if (w.parameter_count) w.parameter_size = human_count(w.parameter_count);
    static const std::map<std::string, std::string> names = {
        {"u4", "INT4"}, {"i4", "INT4"}, {"nf4", "NF4"}, {"u8", "INT8"}, {"i8", "INT8"},
        {"f16", "F16"}, {"bf16", "BF16"}, {"f32", "F32"}, {"f8e4m3", "FP8"}, {"f8e5m2", "FP8"}};
    if (auto it = names.find(w.quantization_level); it != names.end()) w.quantization_level = it->second;
    std::lock_guard g(mtx);
    cache[key] = w;
    return w;
}

std::vector<std::string> model_capabilities(const ModelInfo& m) {
    if (m.embedding) return {"embedding"};
    std::vector<std::string> caps = {"completion"};
    auto t = analyze_template(read_chat_template(m));
    if (t.tools != ToolFormat::None) caps.push_back("tools");
    if (t.thinking) caps.push_back("thinking");
    if (m.vlm) caps.push_back("vision");
    return caps;
}

void remove_model(const ModelInfo& m, const fs::path& models_dir) {
    if (m.source != "models-dir")
        throw std::runtime_error("'" + m.name + "' is in the Ollama store: remove it with Ollama");
    fs::remove_all(m.path);
    std::error_code ec;
    for (auto dir = m.path.parent_path();
         dir != models_dir && dir.has_relative_path() && fs::is_empty(dir, ec) && !ec; dir = dir.parent_path())
        fs::remove(dir, ec);
}

std::string read_chat_template(const ModelInfo& m) {
    if (m.format != ModelFormat::OpenVINO_IR) return {};
    for (const char* file : {"tokenizer_config.json", "processor_config.json", "chat_template.json"}) {
        std::ifstream f(m.path / file);
        if (!f) continue;
        auto j = json::parse(f, nullptr, false);
        if (j.is_discarded() || !j.contains("chat_template")) continue;
        if (auto t = template_from(j["chat_template"]); !t.empty()) return t;
    }
    std::ifstream f(m.path / "chat_template.jinja");
    return f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string();
}

ModelRegistry::ModelRegistry(fs::path models_dir, std::optional<fs::path> ollama_dir)
    : models_dir_(std::move(models_dir)), ollama_dir_(std::move(ollama_dir)) {}

std::string ModelRegistry::normalize(const std::string& name) {
    return name.find(':') == std::string::npos ? name + ":latest" : name;
}

static uint64_t dir_size(const fs::path& p) {
    uint64_t total = 0;
    std::error_code ec;
    for (auto& e : fs::recursive_directory_iterator(p, ec))
        if (e.is_regular_file(ec)) total += e.file_size(ec);
    return total;
}

static std::string synthetic_digest(const fs::path& p) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016zx", std::hash<std::string>{}(fs::absolute(p).string()));
    return buf;
}

// Los LLM que exporta optimum para GenAI son "stateful" y tienen la entrada beam_idx; los modelos de
// embeddings no. Las entradas (Parameter) estan al principio del .xml: basta leer el comienzo.
static bool is_embedding_ir(const fs::path& xml) {
    std::ifstream f(xml, std::ios::binary);
    if (!f) return false;
    std::string head(64 * 1024, '\0');
    f.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(f.gcount()));
    return head.find("type=\"Parameter\"") != std::string::npos && head.find("\"beam_idx\"") == std::string::npos &&
           head.find("\"input_ids\"") != std::string::npos;
}

// Directorios de modelo: models_dir/<nombre> o, con namespace como en Ollama, models_dir/<ns>/<nombre>
// (p. ej. models/batiai/gemma4-e4b:q4 -> "batiai/gemma4-e4b:q4"). Los directorios que empiezan con '.' se ignoran.
void ModelRegistry::scan_models_dir(std::vector<ModelInfo>& out) const {
    std::error_code ec;
    if (!fs::is_directory(models_dir_, ec)) return;

    auto try_add = [&](const fs::directory_entry& e, const std::string& prefix) {
        const auto& p = e.path();
        if (e.is_directory()) {
            const bool vlm = fs::exists(p / "openvino_language_model.xml");
            if (!vlm && !fs::exists(p / "openvino_model.xml")) return false;
            auto xml = p / (vlm ? "openvino_language_model.xml" : "openvino_model.xml");
            out.push_back({normalize(prefix + p.filename().string()), p, ModelFormat::OpenVINO_IR, "models-dir",
                           dir_size(p), synthetic_digest(p), fs::last_write_time(xml, ec), vlm,
                           !vlm && is_embedding_ir(xml)});
            return true;
        }
        if (e.is_regular_file() && p.extension() == ".gguf") {
            out.push_back({normalize(prefix + p.stem().string()), p, ModelFormat::GGUF, "models-dir",
                           e.file_size(ec), synthetic_digest(p), e.last_write_time(ec)});
            return true;
        }
        return false;
    };

    // Hasta 3 niveles: <nombre>, <ns>/<nombre> y hf.co/<org>/<repo> (lo que deja `ov-serve pull hf.co/...`).
    std::function<void(const fs::path&, const std::string&, int)> scan = [&](const fs::path& dir,
                                                                            const std::string& prefix, int depth) {
        std::error_code ec2;
        for (auto& e : fs::directory_iterator(dir, ec2)) {
            const std::string fname = e.path().filename().string();
            if (fname.starts_with(".") || try_add(e, prefix) || !e.is_directory()) continue;
            if (depth < 2) scan(e.path(), prefix + fname + "/", depth + 1);
        }
    };
    scan(models_dir_, "", 0);
}

// Estructura: manifests/<registry>/<namespace>/<modelo>/<tag> (JSON) y blobs/sha256-<hex>.
void ModelRegistry::scan_ollama(std::vector<ModelInfo>& out) const {
    if (!ollama_dir_) return;
    const fs::path manifests = *ollama_dir_ / "manifests";
    std::error_code ec;
    if (!fs::is_directory(manifests, ec)) return;

    for (auto& e : fs::recursive_directory_iterator(manifests, ec)) {
        if (!e.is_regular_file()) continue;
        auto rel = fs::relative(e.path(), manifests, ec);
        std::vector<std::string> parts;
        for (auto& part : rel) parts.push_back(part.string());
        if (parts.size() != 4) continue;
        const auto& [registry, ns, model, tag] = std::tie(parts[0], parts[1], parts[2], parts[3]);

        json manifest;
        try {
            std::ifstream f(e.path());
            manifest = json::parse(f);
        } catch (...) {
            continue;
        }
        for (auto& layer : manifest.value("layers", json::array())) {
            if (layer.value("mediaType", "") != "application/vnd.ollama.image.model") continue;
            std::string digest = layer.value("digest", "");
            std::string blob_name = digest;
            if (auto pos = blob_name.find(':'); pos != std::string::npos) blob_name[pos] = '-';
            fs::path blob = *ollama_dir_ / "blobs" / blob_name;
            if (!fs::exists(blob, ec)) break;

            std::string name = model + ":" + tag;
            if (ns != "library") name = ns + "/" + name;
            if (registry != "registry.ollama.ai") name = registry + "/" + name;
            auto hex = digest.substr(digest.find(':') + 1);
            out.push_back({name, blob, ModelFormat::GGUF, "ollama", layer.value("size", uint64_t{0}), hex,
                           e.last_write_time(ec)});
            break;
        }
    }
}

std::vector<ModelInfo> ModelRegistry::list() const {
    std::vector<ModelInfo> out;
    scan_models_dir(out);
    scan_ollama(out);
    return out;
}

std::optional<ModelInfo> ModelRegistry::find(const std::string& name) const {
    const std::string wanted = normalize(name);
    // models_dir tiene prioridad sobre Ollama (list() los devuelve primero).
    for (auto& m : list())
        if (m.name == wanted) return m;
    return std::nullopt;
}

}  // namespace ovs
