#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ovs {

enum class ModelFormat { OpenVINO_IR, GGUF };

struct ModelInfo {
    std::string name;             // nombre estilo Ollama: "qwen2.5:0.5b", "mi-modelo:latest"
    std::filesystem::path path;   // directorio IR o archivo .gguf
    ModelFormat format;
    std::string source;           // "models-dir" | "ollama"
    uint64_t size = 0;            // bytes en disco
    std::string digest;           // sha256 (Ollama) o hash sintetico
    std::filesystem::file_time_type modified;
    bool vlm = false;             // IR multimodal (openvino_language_model.xml) -> VLMPipeline
};

// Descubre modelos en:
//  - models_dir/<nombre>/openvino_model.xml   -> OpenVINO IR (p.ej. exportado con optimum-cli)
//  - models_dir/<nombre>/openvino_language_model.xml -> OpenVINO IR multimodal (VLM)
//  - models_dir/<nombre>.gguf                  -> GGUF
//  - ~/.ollama/models (manifests + blobs)      -> GGUF de Ollama (opcional)
class ModelRegistry {
public:
    ModelRegistry(std::filesystem::path models_dir, std::optional<std::filesystem::path> ollama_dir);

    std::vector<ModelInfo> list() const;
    std::optional<ModelInfo> find(const std::string& name) const;

    // Normaliza "modelo" -> "modelo:latest".
    static std::string normalize(const std::string& name);

private:
    void scan_models_dir(std::vector<ModelInfo>& out) const;
    void scan_ollama(std::vector<ModelInfo>& out) const;

    std::filesystem::path models_dir_;
    std::optional<std::filesystem::path> ollama_dir_;
};

const char* format_name(ModelFormat f);

// Plantilla de chat de un IR leida de disco, en el orden de GenAI: tokenizer_config.json,
// processor_config.json, chat_template.json y chat_template.jinja. Vacia si no hay (o es GGUF).
std::string read_chat_template(const ModelInfo& m);

}  // namespace ovs
