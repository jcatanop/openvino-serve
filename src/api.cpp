#include "api.hpp"

#include <cctype>
#include <charconv>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>

#include "image.hpp"
#include "pull.hpp"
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

// keep_alive de Ollama: numero (segundos) o duracion de Go ("5m", "30s", "1h30m", "1.5h", "-1m"); por
// compatibilidad tambien una cadena sin unidad ("-1", "300") en segundos. Si no se entiende, el valor por defecto.
std::optional<std::chrono::seconds> parse_keep_alive(const json& body) {
    auto it = body.find("keep_alive");
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (it->is_number()) return std::chrono::seconds(static_cast<int64_t>(it->get<double>()));
    if (!it->is_string()) return std::nullopt;
    const std::string s = it->get<std::string>();
    size_t i = 0;
    double sign = 1;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) sign = s[i++] == '-' ? -1 : 1;
    if (i == s.size()) return std::nullopt;
    double total = 0;
    for (bool first = true; i < s.size(); first = false) {
        size_t j = i;
        while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '.')) ++j;
        if (j == i) return std::nullopt;
        double v = 0;
        try {
            v = std::stod(s.substr(i, j - i));
        } catch (...) {
            return std::nullopt;
        }
        size_t k = j;
        while (k < s.size() && !std::isdigit(static_cast<unsigned char>(s[k])) && s[k] != '.') ++k;
        const std::string unit = s.substr(j, k - j);
        static const std::pair<const char*, double> units[] = {
            {"h", 3600}, {"m", 60}, {"s", 1}, {"ms", 1e-3}, {"us", 1e-6}, {"µs", 1e-6}, {"ns", 1e-9}, {"", 1}};
        double mult = -1;
        for (auto& [name, m] : units)
            if (unit == name) mult = m;
        // Unidad desconocida, o numero sin unidad dentro de una duracion compuesta ("1h30").
        if (mult < 0 || (unit.empty() && (!first || k != s.size()))) return std::nullopt;
        total += v * mult;
        i = k;
    }
    return std::chrono::seconds(static_cast<int64_t>(sign * total));
}

// "model" (o "name", el campo antiguo de Ollama) del cuerpo; vacio si no viene o no es una cadena.
std::string body_model_name(const json& body) {
    for (const char* k : {"model", "name"})
        if (auto it = body.find(k); it != body.end() && it->is_string() && !it->get<std::string>().empty())
            return *it;
    return {};
}

json model_details(const ModelInfo& m) {
    auto w = weights_info(m);
    json d = {{"parent_model", ""}, {"format", format_name(m.format)}, {"family", ""},
              {"families", nullptr}, {"parameter_size", w.parameter_size}, {"quantization_level", w.quantization_level}};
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

// Capacidades estilo Ollama, deducidas de la plantilla de chat y del tipo de pipeline.
json capabilities(const ModelInfo& m) {
    if (m.embedding) return json::array({"embedding"});
    json caps = json::array({"completion"});
    auto t = analyze_template(read_chat_template(m));
    if (t.tools != ToolFormat::None) caps.push_back("tools");
    if (t.thinking) caps.push_back("thinking");
    if (m.vlm) caps.push_back("vision");
    return caps;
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
    if (auto w = weights_info(m); w.parameter_count) mi["general.parameter_count"] = w.parameter_count;
    std::string arch = cfg.value("model_type", "");
    if (!arch.empty()) mi["general.architecture"] = arch;
    else arch = "general";
    if (auto it = tc.find("max_position_embeddings"); it != tc.end() && it->is_number_integer())
        mi[arch + ".context_length"] = *it;
    if (auto it = tc.find("hidden_size"); it != tc.end() && it->is_number_integer())
        mi[arch + ".embedding_length"] = *it;
    return mi;
}

json model_entry(const ModelInfo& m) {
    auto modified = std::chrono::clock_cast<std::chrono::system_clock>(m.modified);
    return {{"name", m.name},
            {"model", m.name},
            {"modified_at", rfc3339(modified)},
            {"size", m.size},
            {"digest", m.digest},
            {"details", model_details(m)},
            {"capabilities", capabilities(m)}};  // Ollama no lo trae en /api/tags; ahorra un /api/show por modelo
}

json timings(const GenerateResult& r) {
    return {{"total_duration", r.total_duration},       {"load_duration", r.load_duration},
            {"prompt_eval_count", r.prompt_eval_count}, {"prompt_eval_duration", r.prompt_eval_duration},
            {"eval_count", r.eval_count},               {"eval_duration", r.eval_duration}};
}

void add_images(std::vector<std::string>& out, const json& j) {
    if (!j.is_array()) return;
    for (auto& img : j)
        if (img.is_string()) out.push_back(img.get<std::string>());
}

GenerateRequest parse_ollama_request(const json& body, bool chat) {
    GenerateRequest req;
    req.model = body.value("model", "");
    req.chat = chat;
    if (chat) {
        req.messages = body.value("messages", json::array());
        // GenAI asocia las imagenes al ultimo mensaje de usuario: se juntan las de toda la conversacion.
        for (auto& m : req.messages)
            if (m.is_object() && m.contains("images")) add_images(req.images_b64, m["images"]);
    } else {
        req.prompt = body.value("prompt", "");
        if (body.contains("images")) add_images(req.images_b64, body["images"]);
    }
    req.system = body.value("system", "");
    req.raw = body.value("raw", false);
    req.options = body.value("options", json::object());
    req.keep_alive = parse_keep_alive(body);
    if (chat && body.contains("tools") && body["tools"].is_array()) req.tools = body["tools"];
    // think: bool, o "low"/"medium"/"high" (gpt-oss) que aqui equivalen a activarlo.
    if (auto it = body.find("think"); it != body.end()) {
        if (it->is_boolean()) req.think = it->get<bool>();
        else if (it->is_string()) req.think = !it->get<std::string>().empty() && *it != "false";
    }
    return req;
}

std::string trim_ws(const std::string& s) {
    const char* ws = " \t\r\n";
    size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

// Decodifica las imagenes base64 de la peticion (lanza InvalidImage).
void decode_images(GenerateRequest& req) {
    for (auto& b64 : req.images_b64) req.images.push_back(decode_image_base64(b64));
    req.images_b64.clear();
}

// format se vuelve a leer del cuerpo original con ordered_json: json ordena las claves alfabeticamente y la
// salida estructurada debe seguir el orden de las propiedades del esquema, como en Ollama.
void read_format(GenerateRequest& req, const std::string& raw_body, bool openai) {
    auto body = nlohmann::ordered_json::parse(raw_body, nullptr, false);
    if (body.is_discarded() || !body.is_object()) return;
    if (!openai) {
        if (body.contains("format")) req.format = body["format"];
        return;
    }
    auto it = body.find("response_format");
    if (it != body.end() && it->is_object() && it->value("type", "") == "json_schema" && it->contains("json_schema"))
        req.format = (*it)["json_schema"].value("schema", nlohmann::ordered_json::object());
}

// Streaming NDJSON: cada linea es un objeto JSON, la ultima con "done": true.
void handle_ollama(const httplib::Request& httpreq, httplib::Response& res, Engine& engine, bool chat) {
    json body = json::parse(httpreq.body, nullptr, false);
    if (body.is_discarded() || !body.is_object()) return send_error(res, 400, "invalid JSON body");

    GenerateRequest req;
    bool stream = true;
    try {  // campos con un tipo inesperado ("model": 5, "stream": null...) -> 400, como Ollama
        req = parse_ollama_request(body, chat);
        stream = body.value("stream", true);
    } catch (const json::exception& e) {
        return send_error(res, 400, std::string("invalid request: ") + e.what());
    }
    read_format(req, httpreq.body, false);
    if (req.model.empty()) return send_error(res, 400, "model is required");

    auto base = [model = req.model](bool done) {
        return json{{"model", model}, {"created_at", rfc3339()}, {"done", done}};
    };
    // Mensaje/respuesta estilo Ollama: thinking y tool_calls solo si hay.
    auto content_field = [chat](json& j, const std::string& text, const std::string& thinking = {},
                                const json& tool_calls = json::array()) {
        if (chat) {
            json m = {{"role", "assistant"}, {"content", text}};
            if (!thinking.empty()) m["thinking"] = thinking;
            if (!tool_calls.empty()) m["tool_calls"] = tool_calls;
            j["message"] = std::move(m);
        } else {
            j["response"] = text;
            if (!thinking.empty()) j["thinking"] = thinking;
        }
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

    // Validar modelo y capacidades antes de empezar el stream para poder devolver 404/400.
    try {
        engine.validate(req);
        decode_images(req);
    } catch (const ModelNotFound& e) {
        return send_error(res, 404, e.what());
    } catch (const Unsupported& e) {
        return send_error(res, 400, e.what());
    } catch (const InvalidImage& e) {
        return send_error(res, 400, e.what());
    }

    if (!stream) {
        try {
            auto r = engine.generate(req, [](const StreamDelta&) { return true; });
            json j = base(true);
            // Con llamadas a herramientas el contenido suele ser solo espacios entre bloques.
            std::string text = r.tool_calls.empty() ? r.text : trim_ws(r.text);
            content_field(j, text, r.thinking, r.tool_calls);
            j["done_reason"] = r.done_reason;
            j.update(timings(r));
            if (!chat) j["context"] = json::array();
            return send_json(res, j);
        } catch (const ModelNotFound& e) {
            return send_error(res, 404, e.what());
        } catch (const Unsupported& e) {
            return send_error(res, 400, e.what());
        } catch (const std::exception& e) {
            return send_error(res, 500, e.what());
        }
    }

    res.set_chunked_content_provider(
        "application/x-ndjson",
        [&engine, req, base, content_field, chat](size_t, httplib::DataSink& sink) {
            try {
                auto r = engine.generate(req, [&](const StreamDelta& d) {
                    json j = base(false);
                    content_field(j, d.content, d.thinking, d.tool_calls);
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
            for (auto& part : m["content"]) {
                std::string type = part.value("type", "");
                if (type == "text") text += part.value("text", "");
                // image_url: {"url": "data:image/png;base64,..."} (las URL http no se descargan)
                if (type == "image_url" && part.contains("image_url")) {
                    const json& iu = part["image_url"];
                    std::string url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
                    if (!url.empty()) req.images_b64.push_back(url);
                }
            }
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
    if (body.contains("tools") && body["tools"].is_array()) req.tools = body["tools"];
    // response_format: {"type":"json_object"} o {"type":"json_schema","json_schema":{"schema":{..}}}
    if (auto it = body.find("response_format"); it != body.end() && it->is_object()) {
        std::string type = it->value("type", "");
        if (type == "json_object") req.format = "json";
    }
    return req;
}


void handle_openai_chat(const httplib::Request& httpreq, httplib::Response& res, Engine& engine) {
    auto invalid = [&](const std::string& msg) {
        send_json(res, json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}, 400);
    };
    json body = json::parse(httpreq.body, nullptr, false);
    if (body.is_discarded() || !body.is_object()) return invalid("invalid JSON body");
    GenerateRequest req;
    bool stream = false;
    try {
        req = parse_openai_request(body);
        stream = body.value("stream", false);
    } catch (const json::exception& e) {
        return invalid(std::string("invalid request: ") + e.what());
    }
    read_format(req, httpreq.body, true);
    if (req.model.empty()) return invalid("model is required");
    try {
        engine.validate(req);
        decode_images(req);
    } catch (const ModelNotFound& e) {
        return send_json(res, json{{"error", {{"message", e.what()}, {"type", "not_found_error"}}}}, 404);
    } catch (const Unsupported& e) {
        return send_json(res, json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}, 400);
    } catch (const InvalidImage& e) {
        return send_json(res, json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}, 400);
    }

    const std::string id = random_id("chatcmpl-");
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();
    auto finish = [](const GenerateResult& r) {
        return !r.tool_calls.empty() ? "tool_calls" : r.done_reason == "length" ? "length" : "stop";
    };
    // tool_calls de Ollama -> OpenAI: id, type y arguments como cadena JSON.
    auto openai_calls = [](const json& calls, size_t first_index = 0) {
        json out = json::array();
        for (size_t i = 0; i < calls.size(); ++i)
            out.push_back({{"index", first_index + i},
                           {"id", random_id("call_")},
                           {"type", "function"},
                           {"function", {{"name", calls[i]["function"]["name"]},
                                         {"arguments", calls[i]["function"]["arguments"].dump()}}}});
        return out;
    };

    if (!stream) {
        try {
            auto r = engine.generate(req, [](const StreamDelta&) { return true; });
            json msg = {{"role", "assistant"}, {"content", r.tool_calls.empty() ? r.text : trim_ws(r.text)}};
            if (!r.thinking.empty()) msg["reasoning_content"] = r.thinking;
            if (!r.tool_calls.empty()) {
                msg["tool_calls"] = openai_calls(r.tool_calls);
                for (auto& c : msg["tool_calls"]) c.erase("index");
            }
            json j = {{"id", id},
                      {"object", "chat.completion"},
                      {"created", created},
                      {"model", req.model},
                      {"choices", json::array({{{"index", 0},
                                                {"message", msg},
                                                {"finish_reason", finish(r)}}})},
                      {"usage", {{"prompt_tokens", r.prompt_eval_count},
                                 {"completion_tokens", r.eval_count},
                                 {"total_tokens", r.prompt_eval_count + r.eval_count}}}};
            return send_json(res, j);
        } catch (const ModelNotFound& e) {
            return send_json(res, json{{"error", {{"message", e.what()}, {"type", "not_found_error"}}}}, 404);
        } catch (const Unsupported& e) {
            return send_json(res, json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}, 400);
        } catch (const std::exception& e) {
            return send_json(res, json{{"error", {{"message", e.what()}, {"type", "api_error"}}}}, 500);
        }
    }

    res.set_chunked_content_provider(
        "text/event-stream", [&engine, req, id, created, finish, openai_calls](size_t, httplib::DataSink& sink) {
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
                size_t n_calls = 0;
                auto r = engine.generate(req, [&](const StreamDelta& d) {
                    json delta = json::object();
                    if (!d.content.empty()) delta["content"] = d.content;
                    if (!d.thinking.empty()) delta["reasoning_content"] = d.thinking;
                    if (!d.tool_calls.empty()) {
                        delta["tool_calls"] = openai_calls(d.tool_calls, n_calls);
                        n_calls += d.tool_calls.size();
                    }
                    return send(chunk_json(delta, nullptr));
                });
                send(chunk_json(json::object(), finish(r)));
            } catch (const std::exception& e) {
                send(json{{"error", {{"message", e.what()}}}});
            }
            std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            return true;
        });
}

enum class EmbedApi { Ollama, OllamaLegacy, OpenAI };

// Vector float -> JSON con la representacion mas corta del float (0.025244797, no 0.02524479664862156):
// nlohmann los pasa a double y los imprimiria con 17 cifras.
json float_array(const std::vector<float>& v) {
    json a = json::array();
    a.get_ref<json::array_t&>().reserve(v.size());
    char buf[32];
    for (float x : v) {
        auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), x);
        a.push_back(ec == std::errc() ? std::strtod(std::string(buf, end).c_str(), nullptr) : double(x));
    }
    return a;
}

// /api/embed {model, input: str|[str], truncate, dimensions, keep_alive} -> {embeddings: [[...]]}
// /api/embeddings {model, prompt} -> {embedding: [...]}   (API antigua de Ollama)
// /v1/embeddings {model, input: str|[str], dimensions} -> {data: [{embedding, index}]}
void handle_embed(const httplib::Request& httpreq, httplib::Response& res, Engine& engine, EmbedApi api) {
    json body = json::parse(httpreq.body, nullptr, false);
    auto fail = [&](int status, const std::string& msg) {
        if (api == EmbedApi::OpenAI)
            return send_json(res, json{{"error", {{"message", msg}, {"type", status == 404 ? "not_found_error"
                                                                                           : "invalid_request_error"}}}},
                             status);
        send_error(res, status, msg);
    };
    if (body.is_discarded() || !body.is_object()) return fail(400, "invalid JSON body");

    EmbedRequest req;
    try {
        req.model = body.value("model", "");
        req.truncate = body.value("truncate", true);
    } catch (const json::exception& e) {
        return fail(400, std::string("invalid request: ") + e.what());
    }
    if (req.model.empty()) return fail(400, "model is required");
    const json in = api == EmbedApi::OllamaLegacy ? body.value("prompt", json("")) : body.value("input", json());
    if (in.is_string()) {
        // Ollama: input "" solo carga el modelo; en la API antigua devuelve un embedding vacio.
        if (!in.get<std::string>().empty() || api == EmbedApi::OpenAI) req.input.push_back(in.get<std::string>());
    } else if (in.is_array()) {
        for (auto& x : in) {
            if (!x.is_string()) return fail(400, "invalid input type: expected a string or an array of strings");
            req.input.push_back(x.get<std::string>());
        }
    } else if (!in.is_null()) {
        return fail(400, "invalid input type: expected a string or an array of strings");
    }
    if (auto it = body.find("dimensions"); it != body.end() && it->is_number_integer() && it->get<int64_t>() > 0)
        req.dimensions = it->get<size_t>();
    req.keep_alive = parse_keep_alive(body);

    try {
        auto r = engine.embed(req);
        if (api == EmbedApi::OllamaLegacy)
            return send_json(res, json{{"embedding", r.embeddings.empty() ? json::array() : float_array(r.embeddings[0])}});
        if (api == EmbedApi::OpenAI) {
            json data = json::array();
            for (size_t i = 0; i < r.embeddings.size(); ++i)
                data.push_back({{"object", "embedding"}, {"embedding", float_array(r.embeddings[i])}, {"index", i}});
            return send_json(res, json{{"object", "list"},
                                       {"data", data},
                                       {"model", req.model},
                                       {"usage", {{"prompt_tokens", r.prompt_eval_count},
                                                  {"total_tokens", r.prompt_eval_count}}}});
        }
        json embeddings = json::array();
        for (auto& e : r.embeddings) embeddings.push_back(float_array(e));
        send_json(res, json{{"model", req.model},
                            {"embeddings", embeddings},
                            {"total_duration", r.total_duration},
                            {"load_duration", r.load_duration},
                            {"prompt_eval_count", r.prompt_eval_count}});
    } catch (const ModelNotFound& e) {
        fail(404, e.what());
    } catch (const Unsupported& e) {
        fail(400, e.what());
    } catch (const std::exception& e) {
        fail(500, e.what());
    }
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
        for (auto& l : engine.loaded()) {
            json e = model_entry(l.model);
            e.erase("modified_at");
            e["expires_at"] = l.never_expires ? "2318-01-01T00:00:00Z" : rfc3339(l.expires_at);
            e["size_vram"] = 0;
            e["device"] = engine.config().device;
            models.push_back(e);
        }
        send_json(res, json{{"models", models}});
    });

    srv.Post("/api/show", [&registry](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        std::string name;
        if (body.is_object()) {
            if (auto it = body.find("model"); it != body.end() && it->is_string()) name = *it;
            if (auto it = body.find("name"); name.empty() && it != body.end() && it->is_string()) name = *it;
        }
        if (name.empty()) return send_error(res, 400, "model is required");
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
                            {"capabilities", capabilities(*m)},
                            {"modified_at", rfc3339(modified)}});
    });

    srv.Post("/api/generate", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_ollama(req, res, engine, false);
    });
    srv.Post("/api/chat", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_ollama(req, res, engine, true);
    });

    // --- Embeddings ---
    srv.Post("/api/embed", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_embed(req, res, engine, EmbedApi::Ollama);
    });
    srv.Post("/api/embeddings", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_embed(req, res, engine, EmbedApi::OllamaLegacy);
    });
    srv.Post("/v1/embeddings", [&engine](const httplib::Request& req, httplib::Response& res) {
        handle_embed(req, res, engine, EmbedApi::OpenAI);
    });

    // --- Gestion de modelos ---
    srv.Post("/api/pull", [&registry](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return send_error(res, 400, "invalid JSON body");
        const std::string name = body_model_name(body);
        bool stream = true;
        if (auto it = body.find("stream"); it != body.end() && it->is_boolean()) stream = it->get<bool>();
        // Resolver antes de responder: un nombre que no existe es un 404/400, no un error a mitad del stream.
        PullPlan plan;
        try {
            plan = resolve_pull(name);
        } catch (const PullError& e) {
            return send_error(res, e.status, e.what());
        }
        std::cerr << "[pull] " << plan.name << " <- hf.co/" << plan.repo << " (" << human_size(plan.total_size())
                  << ")\n";
        if (!stream) {
            try {
                run_pull(plan, registry.models_dir(), [](const json&) { return true; });
                return send_json(res, json{{"status", "success"}});
            } catch (const PullError& e) {
                return send_error(res, e.status, e.what());
            } catch (const std::exception& e) {
                return send_error(res, 500, e.what());
            }
        }
        res.set_chunked_content_provider(
            "application/x-ndjson", [plan, &registry](size_t, httplib::DataSink& sink) {
                try {
                    // Si el cliente se va, se cancela; lo bajado queda en .partial y el siguiente pull continua.
                    run_pull(plan, registry.models_dir(), [&](const json& j) {
                        std::string line = j.dump() + "\n";
                        return sink.is_writable() && sink.write(line.data(), line.size());
                    });
                } catch (const std::exception& e) {
                    std::cerr << "[pull] " << plan.name << ": " << e.what() << "\n";
                    std::string line = json{{"error", e.what()}}.dump() + "\n";
                    if (sink.is_writable()) sink.write(line.data(), line.size());
                }
                sink.done();
                return true;
            });
    });
    // Como `ollama rm`: borra la carpeta (o el .gguf) del modelo; si esta cargado, lo descarga antes.
    srv.Delete("/api/delete", [&registry, &engine](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body, nullptr, false);
        if (!body.is_object()) return send_error(res, 400, "invalid JSON body");
        const std::string name = body_model_name(body);
        if (name.empty()) return send_error(res, 400, "model is required");
        auto m = registry.find(name);
        if (!m) return send_error(res, 404, "model '" + name + "' not found");
        if (m->source != "models-dir")
            return send_error(res, 400, "'" + m->name + "' is in the Ollama store: remove it with Ollama");
        try {
            engine.load_only(m->name, std::chrono::seconds(0));
            fs::remove_all(m->path);
            // Carpetas de namespace que quedan vacias (hf.co/<org>/...), sin salir de la carpeta de modelos.
            std::error_code ec;
            for (auto dir = m->path.parent_path(); dir != registry.models_dir() && dir.has_relative_path() &&
                                                   fs::is_empty(dir, ec) && !ec;
                 dir = dir.parent_path())
                fs::remove(dir, ec);
        } catch (const std::exception& e) {
            return send_error(res, 500, e.what());
        }
        std::cerr << "[api] borrado " << m->name << " (" << m->path.string() << ")\n";
        res.status = 200;
    });
    for (const char* path : {"/api/push", "/api/create", "/api/copy"}) {
        srv.Post(path, [path](const httplib::Request&, httplib::Response& res) {
            send_error(res, 501, std::string(path) + " is not implemented yet in ov-serve");
        });
    }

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
