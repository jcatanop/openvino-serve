#include "output_parser.hpp"

#include <algorithm>
#include <cctype>

using json = nlohmann::json;

namespace ovs {

namespace {

const std::vector<std::string>& control_tokens() {
    static const std::vector<std::string> tokens = {
        "<turn|>", "<|turn>", "<eos>", "<bos>", "<|tool_response>", "<tool_response|>",
        "<|tool>", "<tool|>", "<|think|>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>"};
    return tokens;
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Longitud del sufijo mas largo de s que es prefijo de alguna marca (hay que retenerlo).
size_t partial_suffix(const std::string& s, const std::vector<const std::string*>& tags) {
    size_t keep = 0;
    for (auto* tag : tags) {
        if (tag->empty()) continue;
        for (size_t n = std::min(s.size(), tag->size() - 1); n > keep; --n)
            if (s.compare(s.size() - n, n, *tag, 0, n) == 0) {
                keep = n;
                break;
            }
    }
    return keep;
}

// Fin del primer valor JSON de s (una lista u objeto, tras espacios), contando corchetes fuera de las cadenas.
// npos si aun no se ha cerrado. Si no empieza por [ o {, 0: no es una llamada.
size_t json_value_end(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i == s.size()) return std::string::npos;
    if (s[i] != '[' && s[i] != '{') return 0;
    int depth = 0;
    bool in_str = false, esc = false;
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
        } else if (c == '[' || c == '{') {
            ++depth;
        } else if ((c == ']' || c == '}') && --depth == 0) {
            return i + 1;
        }
    }
    return std::string::npos;
}

// Argumentos de Gemma 4 -> JSON: las cadenas van entre <|"|> y las claves sin comillas.
std::string gemma_args_to_json(const std::string& in) {
    static const std::string q = "<|\"|>";
    std::string out;
    char prev = 0;  // ultimo caracter significativo emitido
    for (size_t i = 0; i < in.size();) {
        if (in.compare(i, q.size(), q) == 0) {
            size_t end = in.find(q, i + q.size());
            if (end == std::string::npos) end = in.size();
            out += json(in.substr(i + q.size(), end - i - q.size())).dump();
            i = std::min(in.size(), end + q.size());
            prev = '"';
            continue;
        }
        char c = in[i];
        if ((prev == '{' || prev == ',') && (std::isalpha(static_cast<unsigned char>(c)) || c == '_')) {
            size_t j = i;
            while (j < in.size() && in[j] != ':' && in[j] != ',' && in[j] != '}') ++j;
            std::string word = trim(in.substr(i, j - i));
            if (j < in.size() && in[j] == ':') {
                out += json(word).dump();
            } else {
                out += word;  // true/false/null dentro de una lista
            }
            i = j;
            prev = out.back();
            continue;
        }
        out += c;
        if (!std::isspace(static_cast<unsigned char>(c))) prev = c;
        ++i;
    }
    return out;
}

// Cuerpo de una llamada -> {"function":{"name":..,"arguments":{..}}}; null si no se entiende.
json parse_tool_call(ToolFormat fmt, const std::string& raw) {
    std::string body = trim(raw);
    std::string name;
    json args;
    if (fmt == ToolFormat::Hermes) {
        auto j = json::parse(body, nullptr, false);
        if (j.is_discarded() || !j.is_object() || !j.contains("name")) return nullptr;
        name = j.value("name", "");
        args = j.contains("arguments") ? j["arguments"] : (j.contains("parameters") ? j["parameters"] : json::object());
    } else if (fmt == ToolFormat::Gemma4) {
        if (body.rfind("call:", 0) == 0) body = body.substr(5);
        size_t brace = body.find('{');
        if (brace == std::string::npos) return nullptr;
        name = trim(body.substr(0, brace));
        args = json::parse(gemma_args_to_json(body.substr(brace)), nullptr, false);
        if (args.is_discarded()) return nullptr;
    } else if (fmt == ToolFormat::Qwen3Coder) {
        if (!body.empty() && body[0] == '{') return parse_tool_call(ToolFormat::Hermes, body);  // por si responde en JSON
        static const std::string fn_tag = "<function=", p_tag = "<parameter=", p_end = "</parameter>";
        size_t f = body.find(fn_tag);
        if (f == std::string::npos) return nullptr;
        size_t gt = body.find('>', f);
        if (gt == std::string::npos) return nullptr;
        name = trim(body.substr(f + fn_tag.size(), gt - f - fn_tag.size()));
        args = json::object();
        // Cada valor es texto literal (puede tener varias lineas): va entre "<parameter=k>\n" y "\n</parameter>".
        for (size_t p = body.find(p_tag, gt); p != std::string::npos;) {
            size_t kgt = body.find('>', p);
            if (kgt == std::string::npos) break;
            std::string key = trim(body.substr(p + p_tag.size(), kgt - p - p_tag.size()));
            size_t vstart = kgt + 1, vend = body.find(p_end, vstart), next = vend;
            if (vend == std::string::npos) {  // sin cierre: hasta el siguiente parametro o el fin de la funcion
                next = std::min(body.find(p_tag, vstart), body.find("</function>", vstart));
                vend = next == std::string::npos ? body.size() : next;
            } else {
                next = vend + p_end.size();
            }
            std::string value = body.substr(vstart, vend - vstart);
            if (!value.empty() && value.front() == '\n') value.erase(0, 1);
            if (!value.empty() && value.back() == '\n') value.pop_back();
            if (!key.empty()) args[key] = value;
            p = next == std::string::npos ? next : body.find(p_tag, next);
        }
    } else {
        return nullptr;
    }
    // Algunos modelos devuelven los argumentos como cadena JSON: Ollama los entrega como objeto.
    if (args.is_string()) {
        auto parsed = json::parse(args.get<std::string>(), nullptr, false);
        if (!parsed.is_discarded()) args = parsed;
    }
    if (args.is_null()) args = json::object();
    if (name.empty()) return nullptr;
    return json{{"function", {{"name", name}, {"arguments", args}}}};
}

}  // namespace

TemplateTraits analyze_template(const std::string& tpl) {
    TemplateTraits t;
    if (contains(tpl, "[TOOL_CALLS]")) {
        t.tools = ToolFormat::Mistral;
        t.needs_special_tokens = true;  // [TOOL_CALLS] es un token especial
    } else if (contains(tpl, "<function=")) t.tools = ToolFormat::Qwen3Coder;  // tambien usa <tool_call>: va antes
    else if (contains(tpl, "<tool_call>")) t.tools = ToolFormat::Hermes;
    else if (contains(tpl, "<|tool_call>")) {
        t.tools = ToolFormat::Gemma4;
        t.needs_special_tokens = true;
    }
    if (contains(tpl, "<|channel>")) {  // Gemma 4: <|channel>thought\n...<channel|>
        t.thinking = true;
        t.think_start = "<|channel>";
        t.think_end = "<channel|>";
        t.needs_special_tokens = true;
    } else if (contains(tpl, "<think>")) {  // Qwen3, DeepSeek-R1...
        t.thinking = true;
        t.think_start = "<think>";
        t.think_end = "</think>";
    }
    return t;
}

OutputParser::OutputParser(const TemplateTraits& traits, bool parse_tools, bool thinking_open) : t_(traits) {
    if (parse_tools) {
        if (t_.tools == ToolFormat::Hermes || t_.tools == ToolFormat::Qwen3Coder) tool_start_ = "<tool_call>", tool_end_ = "</tool_call>";
        if (t_.tools == ToolFormat::Gemma4) tool_start_ = "<|tool_call>", tool_end_ = "<tool_call|>";
        if (t_.tools == ToolFormat::Mistral) tool_start_ = "[TOOL_CALLS]";  // sin cierre: hasta el final
    }
    if (thinking_open && t_.thinking) state_ = State::Thinking;
}

OutputParser::Delta OutputParser::feed(const std::string& chunk) {
    buf_ += chunk;
    Delta d;
    process(d, false);
    return d;
}

OutputParser::Delta OutputParser::finish() {
    Delta d;
    process(d, true);
    return d;
}

json OutputParser::take_new_tool_calls() {
    json out = json::array();
    for (; reported_calls_ < tool_calls_.size(); ++reported_calls_) out.push_back(tool_calls_[reported_calls_]);
    return out;
}

void OutputParser::set_tools(const json& tools) {
    tool_names_.clear();
    tool_params_ = json::object();
    for (auto& t : tools) {
        const json& fn = t.contains("function") ? t["function"] : t;
        if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
        std::string name = fn["name"];
        tool_names_.push_back(name);
        if (fn.contains("parameters") && fn["parameters"].is_object() && fn["parameters"].contains("properties") &&
            fn["parameters"]["properties"].is_object())
            tool_params_[name] = fn["parameters"]["properties"];
    }
}

// Qwen3-Coder escribe todos los valores como texto: los que el esquema declara de otro tipo (integer, number,
// boolean, object, array) se interpretan como JSON si se puede; si no, se quedan como texto.
void OutputParser::convert_arg_types(json& call) const {
    auto& fn = call["function"];
    auto props = tool_params_.find(fn["name"].get<std::string>());
    if (props == tool_params_.end() || !fn["arguments"].is_object()) return;
    for (auto& [key, value] : fn["arguments"].items()) {
        if (!value.is_string() || !props->contains(key) || !(*props)[key].is_object()) continue;
        const json& type = (*props)[key].value("type", json());
        auto non_string = [](const json& t) { return t.is_string() && t.get<std::string>() != "string"; };
        bool convert = non_string(type);
        if (type.is_array()) {  // ["integer","null"]: solo si no admite texto
            convert = std::none_of(type.begin(), type.end(), [](const json& t) { return t == "string"; });
        }
        if (!convert) continue;
        std::string text = trim(value.get<std::string>());
        std::string lower = text;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
        if (lower == "true" || lower == "false" || lower == "null") text = lower;  // a veces escribe True/False
        else if (lower == "none") text = "null";                                   // al estilo de Python
        auto parsed = json::parse(text, nullptr, false);
        if (!parsed.is_discarded()) value = std::move(parsed);
    }
}

void OutputParser::close_tool() {
    if (t_.tools == ToolFormat::Mistral) {  // una lista JSON con todas las llamadas
        std::string body = trim(tool_body_);
        auto j = json::parse(body, nullptr, false);
        if (j.is_discarded()) {  // texto alrededor de la lista: se toma de '[' a ']'
            size_t a = body.find('['), b = body.rfind(']');
            if (a != std::string::npos && b != std::string::npos && b > a)
                j = json::parse(body.substr(a, b - a + 1), nullptr, false);
        }
        if (j.is_object()) j = json::array({j});
        if (j.is_array())
            for (auto& item : j) {
                json call = parse_tool_call(ToolFormat::Hermes, item.dump());
                if (!call.is_null()) tool_calls_.push_back(std::move(call));
            }
        tool_body_.clear();
        return;
    }
    json call = parse_tool_call(t_.tools, tool_body_);
    if (!call.is_null() && t_.tools == ToolFormat::Qwen3Coder) convert_arg_types(call);
    if (!call.is_null()) tool_calls_.push_back(std::move(call));
    tool_body_.clear();
}

void OutputParser::process(Delta& out, bool final) {
    while (!buf_.empty()) {
        if (state_ == State::Content) {
            if (trim_content_) {
                size_t n = 0;
                while (n < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[n]))) ++n;
                buf_.erase(0, n);
                if (buf_.empty()) break;
                trim_content_ = false;
            }
            size_t tpos = tool_start_.empty() ? std::string::npos : buf_.find(tool_start_);
            size_t kpos = t_.think_start.empty() ? std::string::npos : buf_.find(t_.think_start);
            size_t pos = std::min(tpos, kpos);
            if (pos == std::string::npos) {
                std::vector<const std::string*> tags = {&tool_start_, &t_.think_start};
                if (t_.needs_special_tokens)  // no cortar un token de control que luego hay que quitar
                    for (auto& tok : control_tokens()) tags.push_back(&tok);
                size_t keep = final ? 0 : partial_suffix(buf_, tags);
                out.content += buf_.substr(0, buf_.size() - keep);
                buf_.erase(0, buf_.size() - keep);
                break;
            }
            out.content += buf_.substr(0, pos);
            if (pos == tpos) {
                buf_.erase(0, pos + tool_start_.size());
                state_ = State::Tool;
            } else {
                buf_.erase(0, pos + t_.think_start.size());
                state_ = State::Thinking;
                strip_think_header_ = t_.think_start == "<|channel>";
                trim_thinking_ = true;
            }
        } else if (state_ == State::Thinking) {
            if (strip_think_header_) {  // Gemma 4 abre el canal con "thought\n"
                static const std::string hdr = "thought";
                if (buf_.size() < hdr.size() && !final && hdr.compare(0, buf_.size(), buf_) == 0) break;
                if (buf_.compare(0, hdr.size(), hdr) == 0) buf_.erase(0, hdr.size());
                strip_think_header_ = false;
                trim_thinking_ = true;
            }
            if (trim_thinking_) {
                size_t n = 0;
                while (n < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[n]))) ++n;
                buf_.erase(0, n);
                if (buf_.empty()) break;
                trim_thinking_ = false;
            }
            size_t pos = buf_.find(t_.think_end);
            if (pos == std::string::npos) {
                size_t keep = final ? 0 : partial_suffix(buf_, {&t_.think_end});
                out.thinking += buf_.substr(0, buf_.size() - keep);
                buf_.erase(0, buf_.size() - keep);
                break;
            }
            out.thinking += buf_.substr(0, pos);
            buf_.erase(0, pos + t_.think_end.size());
            state_ = State::Content;
            trim_content_ = true;
        } else {  // Tool
            if (tool_end_.empty()) {  // Mistral: sin marca de cierre, la llamada acaba con su lista JSON
                std::string s = tool_body_ + buf_;
                size_t end = json_value_end(s);
                if (end == std::string::npos) {  // aun incompleta
                    tool_body_ = std::move(s);
                    buf_.clear();
                    break;
                }
                tool_body_ = s.substr(0, end);
                buf_ = s.substr(end);
                close_tool();
                state_ = State::Content;
                trim_content_ = true;
                continue;
            }
            size_t pos = buf_.find(tool_end_);
            if (pos == std::string::npos) {
                size_t keep = final ? 0 : partial_suffix(buf_, {&tool_end_});
                tool_body_ += buf_.substr(0, buf_.size() - keep);
                buf_.erase(0, buf_.size() - keep);
                break;
            }
            tool_body_ += buf_.substr(0, pos);
            buf_.erase(0, pos + tool_end_.size());
            close_tool();
            state_ = State::Content;
        }
    }
    // Llamada sin cerrar al terminar (p. ej. el modelo paro en la marca de fin): se intenta igualmente.
    if (final && state_ == State::Tool && !trim(tool_body_).empty()) {
        close_tool();
        state_ = State::Content;
    }
    if (t_.needs_special_tokens) out.content = strip_control_tokens(out.content);
    out.content = filter_bare_json(out.content, final);
}

static bool bare_start(char c) { return c == '{' || c == '[' || c == '<'; }

std::string OutputParser::filter_bare_json(const std::string& content, bool final) {
    if (tool_names_.empty() || bare_ == Bare::Released) return content;
    held_ += content;
    if (bare_ == Bare::Undecided) {
        size_t a = held_.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) {
            if (!final) return {};
            bare_ = Bare::Released;
        } else if (bare_start(held_[a])) {
            bare_ = Bare::Holding;
        } else if (held_.compare(a, 3, "```") == 0) {
            size_t nl = held_.find('\n', a);
            size_t b = nl == std::string::npos ? nl : held_.find_first_not_of(" \t\r\n", nl);
            if (b == std::string::npos && !final) return {};
            bare_ = b != std::string::npos && bare_start(held_[b]) ? Bare::Holding : Bare::Released;
        } else if (held_.size() - a < 3 && std::string("```").compare(0, held_.size() - a, held_, a) == 0 && !final) {
            return {};
        } else {
            bare_ = Bare::Released;
        }
    }
    if (bare_ == Bare::Holding) {
        if (!final) return {};
        if (parse_bare_json(held_)) {
            held_.clear();
            return {};
        }
        bare_ = Bare::Released;
    }
    std::string r = std::move(held_);
    held_.clear();
    return r;
}

// Acepta la respuesta solo si esta formada por objetos JSON de llamada (con nombre declarado)
// y, alrededor, nada mas que vallas ```lang, etiquetas <tag>/</tag>, corchetes, comas y espacios.
// Una llamada suelta puede venir como {"name","arguments"}, {"function":{...}} o envuelta en
// {"tool_calls":[...]} (Gemma 4 lo hace a veces en vez de usar su formato nativo).
bool OutputParser::collect_calls(const json& j, json& calls) const {
    if (!j.is_object()) return false;
    if (auto it = j.find("tool_calls"); it != j.end()) {
        if (!it->is_array() || it->empty()) return false;
        for (auto& item : *it)
            if (!collect_calls(item, calls)) return false;
        return true;
    }
    const json& fn = j.contains("function") && j["function"].is_object() ? j["function"] : j;
    json call = parse_tool_call(ToolFormat::Hermes, fn.dump());
    if (call.is_null()) return false;
    std::string name = call["function"]["name"];
    if (std::find(tool_names_.begin(), tool_names_.end(), name) == tool_names_.end()) return false;
    calls.push_back(std::move(call));
    return true;
}

// En JSON una cadena no puede contener saltos de linea ni tabuladores literales, pero los modelos los meten a
// menudo en el contenido de archivos de varias lineas: se escapan (\n, \r, \t) sin cortar nada. Si aun asi el
// JSON no cierra, la salida esta rota y se deja como texto (nunca se trunca una cadena).
// Devuelve vacio si no hay nada que reparar.
static std::string escape_raw_controls_in_strings(const std::string& text) {
    std::string out;
    bool in_str = false, esc = false, changed = false;
    for (char c : text) {
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            else if (c == '\n' || c == '\r' || c == '\t') {
                out += c == '\n' ? "\\n" : c == '\r' ? "\\r" : "\\t";
                changed = true;
                continue;
            }
        } else if (c == '"') {
            in_str = true;
        }
        out += c;
    }
    return changed ? out : std::string();
}

bool OutputParser::parse_bare_json(const std::string& text) {
    if (parse_bare_json_once(text)) return true;
    auto repaired = escape_raw_controls_in_strings(text);
    return !repaired.empty() && parse_bare_json_once(repaired);
}

bool OutputParser::parse_bare_json_once(const std::string& text) {
    std::vector<std::string> objects;
    std::string rest;
    for (size_t i = 0; i < text.size();) {
        if (text[i] != '{') {
            rest += text[i++];
            continue;
        }
        int depth = 0;
        bool in_str = false, esc = false;
        size_t j = i;
        for (; j < text.size(); ++j) {
            char c = text[j];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
            } else if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}' && --depth == 0) break;
        }
        if (j >= text.size()) return false;  // objeto sin cerrar
        objects.push_back(text.substr(i, j - i + 1));
        i = j + 1;
    }
    if (objects.empty()) return false;
    // Lo que queda tiene que ser solo envoltorio.
    for (size_t i = 0; i < rest.size();) {
        char c = rest[i];
        if (std::isspace(static_cast<unsigned char>(c)) || c == '[' || c == ']' || c == ',') {
            ++i;
        } else if (rest.compare(i, 3, "```") == 0) {
            i += 3;
            while (i < rest.size() && std::isalnum(static_cast<unsigned char>(rest[i]))) ++i;
        } else if (c == '<') {
            size_t j = i + 1;
            if (j < rest.size() && rest[j] == '/') ++j;
            while (j < rest.size() && (std::isalnum(static_cast<unsigned char>(rest[j])) || rest[j] == '_' || rest[j] == '-')) ++j;
            if (j >= rest.size() || rest[j] != '>' || j == i + 1) return false;
            i = j + 1;
        } else {
            return false;
        }
    }
    json calls = json::array();
    for (auto& obj : objects) {
        auto j = json::parse(obj, nullptr, false);
        if (j.is_discarded() || !collect_calls(j, calls)) return false;
    }
    for (auto& c : calls) tool_calls_.push_back(std::move(c));
    return true;
}

std::string strip_control_tokens(const std::string& s) {
    std::string r = s;
    for (auto& tok : control_tokens())
        for (size_t p = r.find(tok); p != std::string::npos; p = r.find(tok, p)) r.erase(p, tok.size());
    return r;
}

}  // namespace ovs
