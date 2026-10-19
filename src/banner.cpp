#include "banner.hpp"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <openvino/genai/version.hpp>

#include "util.hpp"
#include "version.hpp"

namespace ovs {

std::string version_string() { return std::string(OVS_VERSION) + " (commit " + OVS_GIT_COMMIT + ")"; }

namespace {

// Colores ANSI solo si stderr es una terminal.
struct Style {
    bool on = isatty(STDERR_FILENO);
    const char* c(const char* code) const { return on ? code : ""; }
    const char* bold() const { return c("\033[1m"); }
    const char* dim() const { return c("\033[2m"); }
    const char* cyan() const { return c("\033[36m"); }
    const char* green() const { return c("\033[32m"); }
    const char* yellow() const { return c("\033[33m"); }
    const char* reset() const { return c("\033[0m"); }
};

bool has(const std::vector<std::string>& v, const std::string& prefix) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.rfind(prefix, 0) == 0; });
}

}  // namespace

void print_banner(const BannerInfo& in) {
    Style s;
    auto& o = std::cerr;
    const auto gv = ov::genai::get_version();

    // Raw string: el arte ASCII lleva barras invertidas.
    static constexpr const char* kArt = R"(
  ___   __   __          ___    ___   _ __  __   __   ___
 / _ \  \ \ / /  _____  / __|  / _ \ | '__| \ \ / /  / _ \
| (_) |  \ V /  |_____| \__ \ |  __/ | |     \ V /  |  __/
 \___/    \_/           |___/  \___| |_|      \_/    \___|
)";
    o << s.cyan() << s.bold() << kArt
      << s.reset() << "\n"
      << "  " << s.bold() << "Welcome to ov-serve v" << version_string() << s.reset() << "\n"
      << "  A local, Ollama-compatible LLM server powered by OpenVINO GenAI.\n\n";

    o << "  " << s.dim() << "OpenVINO GenAI " << gv.buildNumber << s.reset() << "\n"
      << "  Device       : " << s.bold() << in.device << s.reset();
    if (!in.available_devices.empty()) {
        o << "   (available:";
        for (auto& d : in.available_devices) o << " " << d;
        o << ")";
    }
    std::error_code ec;
    o << "\n  Parallel     : " << in.num_parallel << " requests at once (OpenVINO IR models), KV cache "
      << (in.kv_cache_gb ? std::to_string(in.kv_cache_gb) + " GB" : std::string("auto")) << ", prefix caching on";
    o << "\n  Models dir   : " << in.models_dir
      << (std::filesystem::is_directory(in.models_dir, ec) ? "" : "  (does not exist yet)") << "\n"
      << "  Ollama GGUFs : " << (in.ollama_enabled ? "enabled (--ollama)" : "disabled") << "\n"
      << "  Listening on : " << s.green() << "http://" << in.host << ":" << in.port << s.reset() << "\n\n";

    o << "  " << s.bold() << "Models (" << in.models.size() << ")" << s.reset() << "\n";
    if (in.models.empty()) o << "    (none yet: see the tips below to add one)\n";
    for (auto& m : in.models)
        o << "    - " << m.name << s.dim() << "  [" << format_name(m.format) << (m.vlm ? ", vlm" : "") << ", "
          << human_size(m.size) << ", " << m.source << "]" << s.reset() << "\n";

    o << "\n  " << s.yellow() << s.bold() << "Tips" << s.reset() << "\n";
    o << "    * Point any Ollama client here: OLLAMA_HOST=" << in.host << ":" << in.port
      << " ollama run <model>\n"
      << "      OpenAI clients: base URL http://" << in.host << ":" << in.port << "/v1\n";
    o << "    * Download models with Ollama names (OpenVINO IR from Hugging Face), list and remove them:\n"
         "        ov-serve pull qwen2.5-coder:7b     ov-serve list     ov-serve rm <model>\n";
    if (has(in.available_devices, "GPU") && in.device == "CPU")
        o << "    * An Intel GPU is available: --device GPU processes long prompts much faster (RAG, big\n"
             "      code contexts); the CPU is usually faster at generating tokens on integrated GPUs.\n";
    else if (in.device.rfind("GPU", 0) == 0)
        o << "    * Running on GPU: the first load of each model compiles kernels (can take ~1 min);\n"
             "      they are cached in the cache dir, so later loads take seconds.\n";
    else if (!has(in.available_devices, "GPU"))
        o << "    * No GPU detected. For Intel GPUs install the compute runtime and join the render group:\n"
             "        sudo apt install intel-opencl-icd libze-intel-gpu1 && sudo usermod -aG render $USER\n";
    if (!in.ollama_enabled && in.ollama_store_exists)
        o << "    * Ollama models found in ~/.ollama. Start with --ollama to serve those GGUF files too\n"
             "      (handy for trying a model, but OpenVINO IR models run noticeably faster).\n";
    o << "    * Run with --help for all options. Press Ctrl+C to stop.\n\n";
}

}  // namespace ovs
