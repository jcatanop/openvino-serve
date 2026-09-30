#include "model_registry.hpp"

#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace ovs {

const char* format_name(ModelFormat f) { return f == ModelFormat::GGUF ? "gguf" : "openvino"; }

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

void ModelRegistry::scan_models_dir(std::vector<ModelInfo>& out) const {
    std::error_code ec;
    if (!fs::is_directory(models_dir_, ec)) return;
    for (auto& e : fs::directory_iterator(models_dir_, ec)) {
        const auto& p = e.path();
        if (e.is_directory() && fs::exists(p / "openvino_model.xml")) {
            out.push_back({normalize(p.filename().string()), p, ModelFormat::OpenVINO_IR, "models-dir", dir_size(p),
                           synthetic_digest(p), fs::last_write_time(p / "openvino_model.xml", ec)});
        } else if (e.is_regular_file() && p.extension() == ".gguf") {
            out.push_back({normalize(p.stem().string()), p, ModelFormat::GGUF, "models-dir", e.file_size(ec),
                           synthetic_digest(p), e.last_write_time(ec)});
        }
    }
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
