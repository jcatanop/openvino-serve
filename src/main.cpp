#include <httplib.h>

#include <csignal>
#include <cstdlib>
#include <iostream>
#include <openvino/runtime/core.hpp>
#include <string>

#include "api.hpp"
#include "banner.hpp"
#include "cli.hpp"
#include "engine.hpp"
#include "model_registry.hpp"
#include "pull.hpp"
#include "util.hpp"

namespace {

httplib::Server* g_server = nullptr;

void usage(const char* argv0_path) {
    const std::string name = std::filesystem::path(argv0_path).filename().string();
    const char* argv0 = name.c_str();
    std::cout << "ov-serve: servidor local compatible con Ollama (y OpenAI) sobre OpenVINO GenAI.\n\n"
              << "Uso:\n"
              << "  " << argv0 << " [serve] [opciones]        arrancar el servidor (por defecto en 127.0.0.1:11434)\n"
              << "  " << argv0 << " pull <modelo> [--dry-run] descargar un modelo OpenVINO IR de Hugging Face\n"
              << "  " << argv0 << " list                      listar los modelos (tambien: ls)\n"
              << "  " << argv0 << " rm <modelo>...            borrar modelos\n"
              << "  " << argv0 << " --version | --help\n\n"
              << "<modelo> en pull: nombre de Ollama (qwen3:8b, qwen2.5-coder:7b, qwen3:8b-int8) o hf.co/<org>/<repo>.\n"
              << "  --dry-run muestra el repo, los archivos y el destino sin descargar.\n\n"
              << "Opciones de todos los comandos:\n"
              << "  --models-dir <dir>     carpeta de modelos (default ~/.ov-serve/models, env OVS_MODELS)\n"
              << "  --ollama               incluir los GGUF del almacen de Ollama (~/.ollama/models); lentos en OpenVINO\n"
              << "  --ollama-dir <dir>     como --ollama, con otro almacen de Ollama\n\n"
              << "Opciones del servidor:\n"
              << "  --host <ip>            (default 127.0.0.1, env OVS_HOST)\n"
              << "  --port <n>             (default 11434, env OVS_PORT)\n"
              << "  --device <dev>         CPU | GPU | NPU | AUTO (default CPU, env OVS_DEVICE)\n"
              << "  --cache-dir <dir>      cache de modelos compilados (default ~/.cache/ov-serve)\n"
              << "  --keep-alive <seg>     segundos que el modelo queda cargado (default 300, -1 = siempre)\n"
              << "  --num-predict <n>      tokens maximos por defecto (default 2048)\n"
              << "  --parallel <n>         peticiones que generan a la vez con modelos IR (default 4, env OVS_NUM_PARALLEL)\n"
              << "  --kv-cache <GB>        KV cache para esas peticiones y para recordar conversaciones (default 4;\n"
              << "                         0 = crece segun haga falta, sin recordar varias; env OVS_KV_CACHE)\n"
              << "  --threads <n>          hilos HTTP (default 8)\n\n"
              << "Variables: OVS_LOG_RAW=1 (registrar la salida en crudo del modelo), HF_TOKEN (repos privados en pull).\n";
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
    std::string parallel_env = env_or("OVS_NUM_PARALLEL", ""), kv_env = env_or("OVS_KV_CACHE", "");

    // Subcomandos que no arrancan el servidor: pull, list (ls), rm. Trabajan sobre la carpeta de modelos.
    const std::string cmd = argc >= 2 ? argv[1] : "";
    if (cmd == "pull" || cmd == "list" || cmd == "ls" || cmd == "rm") {
        std::vector<std::string> args;
        bool dry_run = false;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
            else if (a == "--ollama") use_ollama = true;
            else if (a == "--ollama-dir" && i + 1 < argc) ollama_dir = argv[++i], use_ollama = true;
            else if (a == "--dry-run" && cmd == "pull") dry_run = true;
            else if (a == "-h" || a == "--help") return usage(argv[0]), 0;
            else if (!a.empty() && a[0] != '-') args.push_back(a);
            else {
                std::cerr << "Opcion no valida para '" << cmd << "': " << a << " (ver " << argv[0] << " --help)\n";
                return 2;
            }
        }
        const std::filesystem::path dir = ovs::expand_home(models_dir);
        std::optional<std::filesystem::path> ollama;
        if (use_ollama) ollama = ovs::expand_home(ollama_dir);
        ovs::ModelRegistry registry(dir, ollama);
        auto bad_usage = [&](const char* expected) {
            std::cerr << "Uso: " << argv[0] << " " << expected << "\n";
            return 2;
        };
        if (cmd == "pull")
            return args.size() == 1 ? ovs::pull_command(args[0], dir, dry_run)
                                    : bad_usage("pull <modelo> [--dry-run] [--models-dir <dir>]");
        if (cmd == "rm") return args.empty() ? bad_usage("rm <modelo>...") : ovs::rm_command(registry, args);
        return args.empty() ? ovs::list_command(registry) : bad_usage("list [--models-dir <dir>] [--ollama]");
    }
    // `ov-serve serve [opciones]` (como `ollama serve`) es lo mismo que `ov-serve [opciones]`.
    const int first_opt = cmd == "serve" ? 2 : 1;
    if (!cmd.empty() && cmd[0] != '-' && cmd != "serve") {
        std::cerr << "Comando desconocido: " << cmd << " (ver " << argv[0] << " --help)\n";
        return 2;
    }

    // std::stoi/stoul lanzan con valores no numericos ("--port abc"): mensaje y salida 2 en vez de abortar.
    try {
        port = std::stoi(env_or("OVS_PORT", "11434"));
        if (!parallel_env.empty()) cfg.num_parallel = std::stoul(parallel_env);
        if (!kv_env.empty()) cfg.kv_cache_gb = std::stoul(kv_env);
        for (int i = first_opt; i < argc; ++i) {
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
            else if (a == "--parallel") cfg.num_parallel = std::stoul(next());
            else if (a == "--kv-cache") cfg.kv_cache_gb = std::stoul(next());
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
    if (cfg.num_parallel == 0) cfg.num_parallel = 1;
    // Cada peticion en curso ocupa un hilo HTTP: tiene que haber hilos para todas y para /api/ps, /api/tags...
    threads = std::max<int>(threads, static_cast<int>(cfg.num_parallel) + 4);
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
                           std::filesystem::exists(ovs::expand_home(ollama_dir)), {}, registry.list(),
                           cfg.num_parallel, cfg.kv_cache_gb};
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
