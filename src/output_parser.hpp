#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace ovs {

// Como emite el modelo las llamadas a herramientas, deducido de su plantilla de chat.
enum class ToolFormat {
    None,    // la plantilla no admite tools
    Hermes,  // Qwen2.5/Qwen3/Hermes: <tool_call>{"name":..,"arguments":{..}}</tool_call>
    Gemma4,  // Gemma 4: <|tool_call>call:nombre{clave:<|"|>valor<|"|>}<tool_call|>
    Mistral,     // Mistral v0.3: [TOOL_CALLS] [{"name":..,"arguments":{..}}, ...] hasta el final, sin marca de cierre
    Qwen3Coder,  // Qwen3-Coder: <tool_call><function=nombre><parameter=clave>\nvalor\n</parameter></function></tool_call>
};

// Capacidades que se deducen de la plantilla de chat (como hace Ollama con la suya).
struct TemplateTraits {
    ToolFormat tools = ToolFormat::None;
    bool thinking = false;       // admite razonamiento (enable_thinking / <think>)
    std::string think_start;     // marcas del bloque de razonamiento en la salida
    std::string think_end;
    bool needs_special_tokens = false;  // las marcas son tokens especiales: no saltarlos al decodificar
};

TemplateTraits analyze_template(const std::string& chat_template);

// Separa en streaming la salida del modelo en contenido, razonamiento y llamadas a herramientas.
// Retiene lo justo para no cortar una marca a medias entre dos fragmentos.
class OutputParser {
public:
    struct Delta {
        std::string content;
        std::string thinking;
    };

    OutputParser(const TemplateTraits& traits, bool parse_tools, bool thinking_open = false);

    // Respaldo para modelos que responden la llamada como JSON suelto ({"name":..,"arguments":..},
    // a veces en un bloque ```json) en lugar de con sus marcas: solo cuenta si toda la respuesta es
    // ese JSON y el nombre coincide con una herramienta declarada. Mientras pueda serlo, se retiene.
    // tools: la lista de la peticion ([{"type":"function","function":{"name":..,"parameters":{..}}}]). Da los nombres
    // declarados y los tipos de los parametros (Qwen3-Coder escribe los valores como texto sin comillas).
    void set_tools(const nlohmann::json& tools);

    Delta feed(const std::string& chunk);
    Delta finish();  // vacia lo retenido al terminar la generacion

    // Llamadas completas en formato Ollama: [{"function":{"name":..,"arguments":{..}}}]
    const nlohmann::json& tool_calls() const { return tool_calls_; }
    // Llamadas completadas desde la ultima vez (para enviarlas en streaming)
    nlohmann::json take_new_tool_calls();

private:
    enum class State { Content, Thinking, Tool };
    void process(Delta& out, bool final);
    void close_tool();
    void convert_arg_types(nlohmann::json& call) const;
    std::string filter_bare_json(const std::string& content, bool final);
    bool parse_bare_json(const std::string& text);
    bool parse_bare_json_once(const std::string& text);
    bool collect_calls(const nlohmann::json& j, nlohmann::json& calls) const;

    TemplateTraits t_;
    std::string tool_start_, tool_end_;
    State state_ = State::Content;
    std::string buf_;
    std::string tool_body_;
    bool strip_think_header_ = false;
    bool trim_content_ = false;
    bool trim_thinking_ = false;  // tras el razonamiento, el contenido empieza sin espacios
    nlohmann::json tool_calls_ = nlohmann::json::array();
    size_t reported_calls_ = 0;
    std::vector<std::string> tool_names_;
    nlohmann::json tool_params_ = nlohmann::json::object();  // nombre -> parameters.properties
    enum class Bare { Undecided, Holding, Released } bare_ = Bare::Undecided;
    std::string held_;
};

// Quita los tokens especiales de control que no deben llegar al usuario (<turn|>, <eos>...).
std::string strip_control_tokens(const std::string& s);

}  // namespace ovs
