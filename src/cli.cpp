#include "cli.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>

#include "util.hpp"

namespace fs = std::filesystem;

namespace ovs {

namespace {

// "Less than a minute ago", "5 minutes ago", "4 days ago"... como `ollama list`.
std::string time_ago(fs::file_time_type t) {
    auto then = std::chrono::clock_cast<std::chrono::system_clock>(t);
    auto secs = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now() - then).count();
    if (secs < 60) return "Less than a minute ago";
    struct Unit {
        long long secs;
        const char* name;
    };
    static const Unit units[] = {{365LL * 86400, "year"}, {30LL * 86400, "month"}, {7LL * 86400, "week"},
                                 {86400, "day"},          {3600, "hour"},          {60, "minute"}};
    for (auto& u : units)
        if (secs >= u.secs) {
            long long n = secs / u.secs;
            return (n == 1 ? std::string(u.name[0] == 'h' ? "An " : "A ") + u.name
                           : std::to_string(n) + " " + u.name + "s") +
                   " ago";
        }
    return "Less than a minute ago";
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (auto& s : v) out += (out.empty() ? "" : ", ") + s;
    return out;
}

}  // namespace

int list_command(const ModelRegistry& registry) {
    auto models = registry.list();
    if (models.empty()) {
        std::cout << "No models in " << registry.models_dir().string() << ". Download one with:\n"
                  << "  ov-serve pull qwen3:8b\n";
        return 0;
    }
    std::stable_sort(models.begin(), models.end(),
                     [](const ModelInfo& a, const ModelInfo& b) { return a.name < b.name; });
    // Con --ollama un mismo nombre puede estar en los dos sitios (gana la carpeta de modelos): se indica el origen.
    const bool mixed =
        std::any_of(models.begin(), models.end(), [](const ModelInfo& m) { return m.source != "models-dir"; });
    std::vector<std::vector<std::string>> rows = {{"NAME", "ID", "SIZE", "MODIFIED", "CAPABILITIES"}};
    if (mixed) rows[0].push_back("SOURCE");
    for (auto& m : models) {
        rows.push_back({m.name, m.digest.substr(0, 12), human_size(m.size), time_ago(m.modified),
                        join(model_capabilities(m))});
        if (mixed) rows.back().push_back(m.source == "models-dir" ? "ov-serve" : m.source);
    }
    std::vector<size_t> width(rows[0].size(), 0);
    for (auto& r : rows)
        for (size_t i = 0; i < r.size(); ++i) width[i] = std::max(width[i], r[i].size());
    for (auto& r : rows) {
        std::string line;
        for (size_t i = 0; i < r.size(); ++i)
            line += i + 1 < r.size() ? r[i] + std::string(width[i] - r[i].size() + 4, ' ') : r[i];
        std::cout << line << "\n";
    }
    return 0;
}

int rm_command(const ModelRegistry& registry, const std::vector<std::string>& names) {
    int rc = 0;
    for (auto& name : names) {
        auto m = registry.find(name);
        if (!m) {
            std::cerr << "Error: model '" << name << "' not found\n";
            rc = 1;
            continue;
        }
        try {
            remove_model(*m, registry.models_dir());
            std::cout << "deleted '" << m->name << "'\n";
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            rc = 1;
        }
    }
    return rc;
}

}  // namespace ovs
