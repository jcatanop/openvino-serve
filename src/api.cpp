#include "api.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>

#include "util.hpp"
#include "version.hpp"

using json = nlohmann::json;
namespace fs = std::filesystem;

namespace ovs {

static constexpr const char* kVersion = OVS_VERSION;

namespace {

void send_json(httplib::Response& res, const json& j, int status = 200) {
    res.status = status;
    res.set_content(j.dump(), "application/json");
}

void send_error(httplib::Response& res, int status, const std::string& msg) {
    send_json(res, json{{"error", msg}}, status);
}

// keep_alive de Ollama: numero (segundos) o duracion tipo "5m", "30s", "1h", "-1".
std::optional<std::chrono::seconds> parse_keep_alive(const json& body) {
    auto it = body.find("keep_alive");
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (it->is_number()) return std::chrono::seconds(it->get<int64_t>());
    if (!it->is_string()) return std::nullopt;
    std::string s = it->get<std::string>();
    if (s.empty()) return std::nullopt;
    try {
        size_t pos = 0;
        double v = std::stod(s, &pos);
        std::string unit = s.substr(pos);
        double mult = 1;
        if (unit == "ms") mult = 0.001;
        else if (unit == "m") mult = 60;
        else if (unit == "h") mult = 3600;
        return std::chrono::seconds(static_cast<int64_t>(v * mult));
    } catch (...) {
        return std::nullopt;
    }
}

json model_details(const ModelInfo& m) {
    json d = {{"parent_model", ""}, {"format", format_name(m.format)}, {"family", ""},
              {"families", nullptr}, {"parameter_size", ""}, {"quantization_level", ""}};
    if (m.format == ModelFormat::OpenVINO_IR) {
        std::ifstream f(m.path / "config.json");
        if (f) {
            auto cfg = json::parse(f, nullptr, false);
            if (!cfg.is_discarded() && cfg.contains("model_type")) {
                d["family"] = cfg["model_type"];
                d["families"] = json::array({cfg["model_type"]});
            }
        }
    }
    return d;
}

// model_info estilo Ollama; incluye "<arquitectura>.context_length" si config.json lo trae.
json model_info(const ModelInfo& m) {
    json mi = {{"general.path", m.path.string()}, {"general.source", m.source}};
    if (m.format != ModelFormat::OpenVINO_IR) return mi;
    std::ifstream f(m.path / "config.json");
    if (!f) return mi;
    auto cfg = json::parse(f, nullptr, false);
    if (cfg.is_discarded()) return mi;
    const json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;  // VLM: config del LLM anidada
    std::string arch = cfg.value("model_type", "");
    if (!arch.empty()) mi["general.architecture"] = arch;
    else arch = "general";
    if (auto it = tc.find("max_position_embeddings"); it != tc.end() && it->is_number_integer())
        mi[arch + ".context_length"] = *it;
    return mi;
}

json model_entry(const ModelInfo& m) {
    auto modified = std::chrono::clock_cast<std::chrono::system_clock>(m.modified);
    return {{"name", m.name},
            {"model", m.name},
            {"modified_at", rfc3339(modified)},
            {"size", m.size},
            {"digest", m.digest},
            {"details", model_details(m)}};
}

json timings(const GenerateResult& r) {
    return {{"total_duration", r.total_duration},       {"load_duration", r.load_duration},
            {"prompt_eval_count", r.prompt_eval_count}, {"prompt_eval_duration", r.prompt_eval_duration},
            {"eval_count", r.eval_count},               {"eval_duration", r.eval_duration}};
}

GenerateRequest parse_ollama_request(const json& body, bool chat) {
    GenerateRequest req;
    req.model = body.value("model", "");
    req.chat = chat;
    if (chat) req.messages = body.value("messages", json::array());
    else req.prompt = body.value("prompt", "");
    req.system = body.value("system", "");
    req.raw = body.value("raw", false);
    req.options = body.value("options", json::object());
    req.keep_alive = parse_keep_alive(body);
    return req;
}

bool non_empty(const json& j, const char* key) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return false;
    if (it->is_array() || it->is_object() || it->is_string()) return !it->empty() && *it != "";
    return true;
}

// Devuelve el motivo si la peticion usa algo que ov-serve aun no implementa.
std::string unsupported_fields(const json& body) {
    if (non_empty(body, "tools")) return "does not support tools";
    if (non_empty(body, "format")) return "does not support format (structured output) in ov-serve yet";
    if (non_empty(body, "images")) return "does not support images in ov-serve yet";
    for (auto& m : body.value("messages", json::array()))
        if (m.is_object() && non_empty(m, "images")) return "does not support images in ov-serve yet";
    return {};
}

// Streaming NDJSON: cada linea es un objeto JSON, la ultima con "done": true.
void handle_ollama(const httplib::Request& httpreq, httplib::Response& res, const ModelRegistry& registry,
                   Engine& engine, bool chat) {
    json body = json::parse(httpreq.body, nullptr, false);
    if (body.is_discarded()) return send_error(res, 400, "invalid JSON body");

    GenerateRequest req = parse_ollama_request(body, chat);
    if (req.model.empty()) return send_error(res, 400, "model is required");
    // Aun no soportados: mejor un 400 explicito (como Ollama) que ignorarlos en silencio.
    if (auto u = unsupported_fields(body); !u.empty()) return send_error(res, 400, req.model + " " + u);

    auto base = [model = req.model](bool done) {
        return json{{"model", model}, {"created_at", rfc3339()}, {"done", done}};
    };
    auto content_field = [chat](json& j, const std::string& text) {
        if (chat) j["message"] = {{"role", "assistant"}, {"content", text}};
        else j["response"] = text;
    };

    // Peticion vacia => solo cargar/descargar el modelo (comportamiento de Ollama).
    bool empty = chat ? req.messages.empty() : req.prompt.empty();
    if (empty) {
        try {
            int64_t load_ns = engine.load_only(req.model, req.keep_alive);
            json j = base(true);
            content_field(j, "");
            bool unloading = req.keep_alive && req.keep_alive->count() == 0;
            j["done_reason"] = unloading ? "unload" : "load";
            if (!unloading) j["load_duration"] = load_ns;
            return send_json(res, j);
        } catch (const ModelNotFound& e) {
            return send_error(res, 404, e.what());
        } catch (const std::exception& e) {
            return send_error(res, 500, e.what());
        }
    }

    const bool stream = body.value("stream", true);
    if (!stream) {
        try {
            auto r = engine.generate(req, [](const std::string&) { return true; });
            json j = base(true);
            content_field(j, r.text);
            j["done_reason"] = r.done_reason;
            j.update(timings(r));
            if (!chat) j["context"] = json::array();
            return send_json(res, j);
        } catch (const ModelNotFound& e) {
            return send_error(res, 404, e.what());
        } catch (const std::exception& e) {
            return send_error(res, 500, e.what());
        }
    }

    // Validar el modelo antes de empezar el stream para poder devolver 404.
    if (!registry.find(req.model)) return send_error(res, 404, "model '" + req.model + "' not found");
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [&engine, req, base, content_field, chat](size_t, httplib::DataSink& sink) {
            try {
                auto r = engine.generate(req, [&](const std::string& chunk) {
                    json j = base(false);
                    content_field(j, chunk);
                    std::string line = j.dump() + "\n";
                    return sink.is_writable() && sink.write(line.data(), line.size());
                });
                json j = base(true);
                content_field(j, "");
                j["done_reason"] = r.done_reason;
                j.update(timings(r));
                if (!chat) j["context"] = json::array();
                std::string line = j.dump() + "\n";
                sink.write(line.data(), line.size());
            } catch (const std::exception& e) {
                std::string line = json{{"error", e.what()}}.dump() + "\n";
                sink.write(line.data(), line.size());
            }
            sink.done();
            return true;
        });
}

std::string random_id(const char* prefix) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s%012llx", prefix, static_cast<unsigned long long>(rng() & 0xffffffffffffULL));
    return buf;
}

// OpenAI /v1/chat/completions -> GenerateRequest
GenerateRequest parse_openai_request(const json& body) {
    GenerateRequest req;
    req.model = body.value("model", "");
    req.chat = true;
    req.messages = json::array();
    for (auto& m : body.value("messages", json::array())) {
        json out = m;
        // content puede ser una lista de partes [{type:"text", text:"..."}]
        if (m.contains("content") && m["content"].is_array()) {
            std::string text;
            for (auto& part : m["content"])
                if (part.value("type", "") == "text") text += part.value("text", "");
            out["content"] = text;
        } else if (!m.contains("content") || m["content"].is_null()) {
            out["content"] = "";
        }
        req.messages.push_back(out);
    }
    json& o = req.options;
    if (body.contains("temperature")) o["temperature"] = body["temperature"];
    if (body.contains("top_p")) o["top_p"] = body["top_p"];
    if (body.contains("seed")) o["seed"] = body["seed"];
    if (body.contains("stop")) o["stop"] = body["stop"];
    if (body.contains("presence_penalty")) o["presence_penalty"] = body["presence_penalty"];
    if (body.contains("frequency_penalty")) o["frequency_penalty"] = body["frequency_penalty"];
    for (const char* k : {"max_completion_tokens", "max_tokens"})
        if (body.contains(k) && body[k].is_number_integer()) o["num_predict"] = body[k];
    return req;
}

void handle_openai_chat(const httplib::Request& httpreq, httplib::Response& res, Engine& engine) {
    json body = json::parse(httpreq.body, nullptr, false);
    if (body.is_discarded()) return send_error(res, 400, "invalid JSON body");
    GenerateRequest req = parse_openai_request(body);
    if (non_empty(body, "tools"))
        return send_json(res, json{{"error", {{"message", req.model + " does not support tools"}, {"type", "invalid_request_error"}}}}, 400);
    if (req.model.empty()) return send_error(res, 400, "model is required");

    const std::string id = random_id("chatcmpl-");
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();
    auto finish = [](const std::string& reason) { return reason == "length" ? "length" : "stop"; };

    if (!body.value("stream", false)) {
        try {
            auto r = engine.generate(req, [](const std::string&) { return true; });
            json j = {{"id", id},
                      {"object", "chat.completion"},
                      {"created", created},
                      {"model", req.model},
                      {"choices", json::array({{{"index", 0},
                                                {"message", {{"role", "assistant"}, {"content", r.text}}},
                                                {"finish_reason", finish(r.done_reason)}}})},
                      {"usage", {{"prompt_tokens", r.prompt_eval_count},
                                 {"completion_tokens", r.eval_count},
                                 {"total_tokens", r.prompt_eval_count + r.eval_count}}}};
            return send_json(res, j);
        } catch (const ModelNotFound& e) {
            return send_json(res, json{{"error", {{"message", e.what()}, {"type", "not_found_error"}}}}, 404);
        } catch (const std::exception& e) {
            return send_json(res, json{{"error", {{"message", e.what()}, {"type", "api_error"}}}}, 500);
        }
    }

    res.set_chunked_content_provider(
        "text/event-stream", [&engine, req, id, created, finish](size_t, httplib::DataSink& sink) {
            auto chunk_json = [&](const json& delta, const json& finish_reason) {
                return json{{"id", id},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", req.model},
                            {"choices", json::array({{{"index", 0}, {"delta", delta},
                                                      {"finish_reason", finish_reason}}})}};
            };
            auto send = [&](const json& j) {
                std::string ev = "data: " + j.dump() + "\n\n";
                return sink.is_writable() && sink.write(ev.data(), ev.size());
            };
            try {
                send(chunk_json({{"role", "assistant"}, {"content", ""}}, nullptr));
                auto r = engine.generate(req, [&](const std::string& c) { return send(chunk_json({{"content", c}}, nullptr)); });
                send(chunk_json(json::object(), finish(r.done_reason)));
            } catch (const std::exception& e) {
                send(json{{"error", {{"message", e.what()}}}});
            }
            std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            return true;
        });
}

}  // namespace

void register_routes(httplib::Server& srv, const ModelRegistry& registry, Engine& engine) {
    srv.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                             {"Access-Control-Allow-Headers", "*"},
                             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
    srv.Options(".*", [](const httplib::Request&, httplib::Response& res) { res.status = 204; });

    srv.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("Ollama is running", "text/plain");
    });
    srv.Get("/api/version", [](const httplib::Request&, httplib::Response& res) {
        send_json(res, json{{"version", kVersion}});
    });

    srv.Get("/api/tags", [&registry](const httplib::Request&, httplib::Response& res) {
        json models = json::array();
        for (auto& m : registry.list()) models.push_back(model_entry(m));
        send_json(res, json{{"models", models}});
    });

    srv.Get("/api/ps", [&engine](const httplib::Request&, httplib::Response& res) {
        json models = json::array();
        if (auto l = engine.loaded()) {
            json e = model_entry(l->model);
            e.erase("modified_at");
            e["expires_at"] = l->never_expires ? "2318-01-01T00:00:00Z" : rfc3339(l->expires_at);
            e["size_vram"] = 0;
            e["device"] = engine.config().device;
            models.push_back(e);
        }
        send_json(res, json{{"models", models}});
    });

    srv.Post("/api/show", [&registry](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        std::string name = body.is_discarded() ? "" : body.value("model", "");
        if (name.empty() && !body.is_discarded()) name = body.value("name", "");
        auto m = registry.find(name);
        if (!m) {
            std::cerr << "[api] /api/show sin modelo para body=" << req.body << "\n";
            return send_error(res, 404, "model '" + name + "' not found");
        }
        auto modified = std::chrono::clock_cast<std::chrono::system_clock>(m->modified);
        send_json(res, json{{"modelfile", ""},
                            {"parameters", ""},
                            {"template", ""},
                            {"details", model_details(*m)},
                            {"model_info", model_info(*m)},
                            {"capabilities", json::array({"completion"})},
                            {"modified_at", rfc3339(modified)}});
    });

    srv.Post("/api/generate", [&registry, &engine](const httplib::Request& req, httplib::Response& res) {
        handle_ollama(req, res, registry, engine, false);
    });
    srv.Post("/api/chat", [&registry, &engine](const httplib::Request& req, httplib::Response& res) {
        handle_ollama(req, res, registry, engine, true);
    });

    for (const char* path : {"/api/pull", "/api/push", "/api/create", "/api/copy", "/api/embed", "/api/embeddings"}) {
        srv.Post(path, [path](const httplib::Request&, httplib::Response& res) {
            send_error(res, 501, std::string(path) + " is not implemented yet in ov-serve");
        });
    }
    srv.Delete("/api/delete", [](const httplib::Request&, httplib::Response& res) {
        send_error(res, 501, "/api/delete is not implemented yet in ov-serve");
    });

    // --- Compatibilidad OpenAI ---
    srv.Get("/v1/models", [&registry](const httplib::Request&, httplib::Response& res) {
        json data = json::array();
        for (auto& m : registry.list()) {
            auto modified = std::chrono::clock_cast<std::chrono::system_clock>(m.modified);
            data.push_back({{"id", m.name},
                            {"object", "model"},
                            {"created", std::chrono::duration_cast<std::chrono::seconds>(
                                            modified.time_since_epoch()).count()},
                            {"owned_by", m.source}});
        }
        send_json(res, json{{"object", "list"}, {"data", data}});
    });
    srv.Post("/v1/chat/completions", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_openai_chat(req, res, engine);
    });

    srv.set_logger([](const httplib::Request& req, const httplib::Response& res) {
        std::cerr << "[http] " << req.method << " " << req.path << " -> " << res.status << "\n";
    });
}

}  // namespace ovs
