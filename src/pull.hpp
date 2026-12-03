#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace ovs {

// Error de pull con el codigo HTTP que debe devolver la API: 400 nombre no valido o ambiguo, 404 no hay IR
// publicado, 409 conflicto con una carpeta existente o con otra descarga, 502 fallo al hablar con Hugging Face.
class PullError : public std::runtime_error {
public:
    PullError(int status, const std::string& msg) : std::runtime_error(msg), status(status) {}
    int status;
};

struct PullFile {
    std::string name;      // ruta dentro del repo
    uint64_t size = 0;
    std::string sha256;    // archivos LFS (los grandes)
    std::string git_sha1;  // el resto: sha1 de blob de git
};

struct PullPlan {
    std::string name;      // nombre en el servidor: "qwen3:8b", "hf.co/OpenVINO/Qwen3-8B-int4-ov:latest"
    std::string dir;       // carpeta relativa dentro de la carpeta de modelos
    std::string repo;      // "OpenVINO/Qwen3-8B-int4-ov"
    std::string revision;  // commit: todos los archivos salen de la misma version del repo
    std::vector<PullFile> files;
    uint64_t total_size() const;
};

// Traduce un nombre a un repo de Hugging Face con un modelo OpenVINO IR ya convertido (consulta la red):
//  - "hf.co/<org>/<repo>" (o "huggingface.co/..."): ese repo, como en Ollama;
//  - nombre de Ollama "familia[:tag]": se busca en huggingface.co/OpenVINO. El tag admite tamano, variante y
//    cuantizacion ("8b", "1.5b-base", "8b-int8"); por defecto int4. qwen3:8b -> OpenVINO/Qwen3-8B-int4-ov.
// Lanza PullError.
PullPlan resolve_pull(const std::string& name);

// Progreso como el de /api/pull de Ollama: {"status":..} o {"status","digest","total","completed"}.
// Devolver false cancela (lo descargado se conserva y el siguiente pull continua).
using PullProgress = std::function<bool(const nlohmann::json&)>;

// Descarga el plan en <models_dir>/<dir>: primero en <models_dir>/.partial/<dir> (reanudable, con verificacion
// de hashes) y al final se mueve, asi el servidor nunca ve un modelo a medias. No sobrescribe una carpeta que no
// haya creado un pull anterior. Lanza PullError (o std::exception si falla el disco).
void run_pull(const PullPlan& plan, const std::filesystem::path& models_dir, const PullProgress& progress);

// `ov-serve pull <modelo>`: descarga con progreso en la terminal. Devuelve el codigo de salida.
int pull_command(const std::string& name, const std::filesystem::path& models_dir, bool dry_run);

}  // namespace ovs
