#include <httplib.h>

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <openvino/runtime/core.hpp>
#include <string>

#include "api.hpp"
#include "banner.hpp"
#include "engine.hpp"
#include "model_registry.hpp"
#include "pull.hpp"
#include "util.hpp"

namespace {

httplib::Server* g_server = nullptr;

void usage(const char* argv0) {
    std::cout << "Uso: " << argv0 << " [opciones]                 servidor (API de Ollama y OpenAI)\n"
              << "     " << argv0 << " pull <modelo> [--dry-run]  descargar un modelo OpenVINO IR de Hugging Face\n"
              << "        <modelo>: nombre de Ollama (qwen3:8b, qwen2.5-coder:7b, qwen3:8b-int8) o hf.co/<org>/<repo>\n"
              << "        --dry-run: solo muestra que repo y archivos se descargarian\n\n"
              << "  --host <ip>            (default 127.0.0.1, env OVS_HOST)\n"
              << "  --port <n>             (default 11434, env OVS_PORT)\n"
              << "  --models-dir <dir>     modelos OpenVINO IR / .gguf (default ~/.ov-serve/models, env OVS_MODELS)\n"
              << "  --ollama               listar tambien los GGUF de Ollama (~/.ollama/models); lentos en OpenVINO\n"
              << "  --ollama-dir <dir>     como --ollama, con otro almacen de Ollama\n"
              << "  --device <dev>         CPU | GPU | NPU | AUTO (default CPU, env OVS_DEVICE)\n"
              << "  --cache-dir <dir>      cache de modelos compilados (default ~/.cache/ov-serve)\n"
              << "  --keep-alive <seg>     segundos que el modelo queda cargado (default 300, -1 = siempre)\n"
              << "  --num-predict <n>      tokens maximos por defecto (default 2048)\n"
              << "  --threads <n>          hilos HTTP (default 8)\n"
              << "  --version              muestra la version y termina\n";
}

std::string env_or(const char* name, std::string def) {
    const char* v = std::getenv(name);
    return v && *v ? v : def;
}

}  // namespace

int main(int argc, char** argv) {
    // Escribir en una conexion que el otro lado ya cerro no debe matar el proceso (descargas de pull, clientes).
    std::signal(SIGPIPE, SIG_IGN);
    std::string host = env_or("OVS_HOST", "127.0.0.1");
    int port = 11434;
    // Fijo en el home (como ~/.ollama/models) y no relativo al directorio actual: el binario instalado
    // (scripts/install.sh) encuentra los modelos se ejecute desde donde se ejecute, y cada usuario los suyos.
    std::string models_dir = env_or("OVS_MODELS", "~/.ov-serve/models");
    std::string ollama_dir = "~/.ollama/models";
    bool use_ollama = false;  // los GGUF via OpenVINO rinden peor que los IR: solo bajo demanda
    int threads = 8;
    ovs::EngineConfig cfg;
    cfg.device = env_or("OVS_DEVICE", "CPU");
    cfg.cache_dir = "~/.cache/ov-serve";

    // Subcomando: ov-serve pull <modelo> [--dry-run] [--models-dir <dir>]
    if (argc >= 2 && std::string(argv[1]) == "pull") {
        std::string model;
        bool dry_run = false;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dry-run") dry_run = true;
            else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
            else if (a == "-h" || a == "--help") return usage(argv[0]), 0;
            else if (!a.empty() && a[0] != '-' && model.empty()) model = a;
            else {
                std::cerr << "Uso: " << argv[0] << " pull <modelo> [--dry-run] [--models-dir <dir>]\n";
                return 2;
            }
        }
        if (model.empty()) {
            std::cerr << "Uso: " << argv[0] << " pull <modelo> [--dry-run] [--models-dir <dir>]\n";
            return 2;
        }
        return ovs::pull_command(model, ovs::expand_home(models_dir), dry_run);
    }

    // std::stoi/stoul lanzan con valores no numericos ("--port abc"): mensaje y salida 2 en vez de abortar.
    try {
        port = std::stoi(env_or("OVS_PORT", "11434"));
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) {
                    std::cerr << "Falta valor para " << a << "\n";
                    std::exit(2);
                }
                return argv[++i];
            };
            if (a == "--host") host = next();
            else if (a == "--port") port = std::stoi(next());
            else if (a == "--models-dir") models_dir = next();
            else if (a == "--ollama") use_ollama = true;
            else if (a == "--ollama-dir") ollama_dir = next(), use_ollama = true;
            else if (a == "--no-ollama") use_ollama = false;  // compatibilidad: ya es el comportamiento por defecto
            else if (a == "--device") cfg.device = next();
            else if (a == "--cache-dir") cfg.cache_dir = next();
            else if (a == "--keep-alive") cfg.default_keep_alive = std::chrono::seconds(std::stoll(next()));
            else if (a == "--num-predict") cfg.default_num_predict = std::stoul(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "-v" || a == "--version") {
                std::cout << "ov-serve " << ovs::version_string() << "\n";
                return 0;
            } else if (a == "-h" || a == "--help") {
                usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Opcion desconocida: " << a << "\n";
                usage(argv[0]);
                return 2;
            }
        }
    } catch (const std::logic_error& e) {  // invalid_argument / out_of_range
        std::cerr << "Valor numerico no valido en las opciones (o en OVS_PORT): " << e.what() << "\n";
        return 2;
    }
    cfg.cache_dir = ovs::expand_home(cfg.cache_dir);

    std::optional<std::filesystem::path> ollama;
    if (use_ollama) ollama = ovs::expand_home(ollama_dir);
    models_dir = ovs::expand_home(models_dir);
    ovs::ModelRegistry registry(models_dir, ollama);
    ovs::Engine engine(registry, cfg);

    httplib::Server srv;
    srv.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
    srv.set_read_timeout(std::chrono::minutes(10));
    srv.set_write_timeout(std::chrono::minutes(10));
    // cpp-httplib activa SO_REUSEPORT por defecto: dos ov-serve podrian escuchar en el mismo puerto y
    // repartirse las peticiones. Solo SO_REUSEADDR, para que un segundo arranque falle como en Ollama.
    srv.set_socket_options([](socket_t sock) {
        int yes = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    });
    ovs::register_routes(srv, registry, engine);

    g_server = &srv;
    std::signal(SIGINT, [](int) { g_server->stop(); });
    std::signal(SIGTERM, [](int) { g_server->stop(); });

    ovs::BannerInfo banner{host, port, cfg.device, models_dir, ollama.has_value(),
                           std::filesystem::exists(ovs::expand_home(ollama_dir)), {}, registry.list()};
    try {
        banner.available_devices = ov::Core().get_available_devices();
    } catch (const std::exception&) {
        // sin dispositivos listables: el banner simplemente no los muestra
    }
    ovs::print_banner(banner);

    if (!srv.listen(host, port)) {
        std::cerr << "No se pudo escuchar en " << host << ":" << port << " (¿Ollama ya esta corriendo?)\n";
        return 1;
    }
    return 0;
}
