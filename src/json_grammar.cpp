#include "json_grammar.hpp"

#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <vector>

using ojson = nlohmann::ordered_json;

namespace ovs {

namespace {

// Reglas basicas, comunes a todas las gramaticas. "space" es lo unico que separa elementos.
const char* kBase = R"(space ::= "" | " " | "\n" [ \t]{0,20}
char ::= [^"\\\x00-\x1F\x7F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
string ::= "\"" char* "\"" space
integral ::= "0" | [1-9] [0-9]{0,15}
integer ::= "-"? integral space
number ::= "-"? integral ("." [0-9]+)? ([eE] [-+]? [0-9]+)? space
boolean ::= ("true" | "false") space
null ::= "null" space
value ::= object_any | array_any | string | number | boolean | null
object_any ::= "{" space (string ":" space value ("," space string ":" space value)*)? "}" space
array_any ::= "[" space (value ("," space value)*)? "]" space
)";

// Literal de cadena EBNF (entre comillas, con \ " y controles escapados).
std::string quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02X", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

// Un valor JSON concreto (enum/const) tal como debe aparecer en la salida.
std::string literal(const ojson& v) { return quote(v.dump()) + " space"; }

class Builder {
public:
    explicit Builder(const ojson& root) : root_(root) {}

    std::string build() {
        std::string expr = visit(root_);
        std::ostringstream out;
        out << "root ::= " << expr << "\n" << kBase;
        for (auto& r : rules_) out << r << "\n";
        return out.str();
    }

private:
    std::string new_rule(const std::string& expr) {
        std::string name = "r" + std::to_string(rules_.size());
        rules_.push_back(name + " ::= " + expr);
        return name;
    }

    std::string alternatives(const std::vector<std::string>& alts) {
        if (alts.empty()) throw InvalidSchema("empty enum/anyOf in format schema");
        if (alts.size() == 1) return alts[0];
        std::string e = "(";
        for (size_t i = 0; i < alts.size(); ++i) e += (i ? " | " : "") + alts[i];
        return e + ")";
    }

    const ojson& resolve(const std::string& ref) {
        for (const char* prefix : {"#/$defs/", "#/definitions/"}) {
            std::string p = prefix;
            if (ref.rfind(p, 0) != 0) continue;
            const char* key = p == "#/$defs/" ? "$defs" : "definitions";
            auto name = ref.substr(p.size());
            if (root_.contains(key) && root_[key].contains(name)) return root_[key][name];
        }
        throw InvalidSchema("unsupported $ref in format schema: " + ref);
    }

    std::string visit(const ojson& s) {
        if (s.is_boolean()) return s.get<bool>() ? "value" : throw InvalidSchema("schema 'false' accepts nothing");
        if (!s.is_object()) throw InvalidSchema("invalid format schema");

        if (auto it = s.find("$ref"); it != s.end() && it->is_string()) {
            const std::string ref = it->get<std::string>();
            if (auto r = refs_.find(ref); r != refs_.end()) return r->second;
            // Se reserva el nombre antes de visitar para admitir esquemas recursivos.
            std::string name = "ref" + std::to_string(refs_.size());
            refs_[ref] = name;
            std::string expr = visit(resolve(ref));
            rules_.push_back(name + " ::= " + expr);
            return name;
        }
        if (auto it = s.find("const"); it != s.end()) return literal(*it);
        if (auto it = s.find("enum"); it != s.end() && it->is_array()) {
            std::vector<std::string> alts;
            for (auto& v : *it) alts.push_back(literal(v));
            return alternatives(alts);
        }
        for (const char* k : {"anyOf", "oneOf"})
            if (auto it = s.find(k); it != s.end() && it->is_array()) {
                std::vector<std::string> alts;
                for (auto& sub : *it) alts.push_back(visit(sub));
                return alternatives(alts);
            }
        if (auto it = s.find("allOf"); it != s.end() && it->is_array() && it->size() == 1) return visit((*it)[0]);

        if (auto it = s.find("type"); it != s.end() && it->is_array()) {
            std::vector<std::string> alts;
            for (auto& t : *it) {
                ojson copy = s;
                copy["type"] = t;
                alts.push_back(visit(copy));
            }
            return alternatives(alts);
        }
        std::string type = s.value("type", "");
        if (type.empty()) {
            if (s.contains("properties")) type = "object";
            else if (s.contains("items")) type = "array";
        }
        if (type == "object") return object(s);
        if (type == "array") return array(s);
        if (type == "string") return string(s);
        if (type == "integer") return "integer";
        if (type == "number") return "number";
        if (type == "boolean") return "boolean";
        if (type == "null") return "null";
        return "value";
    }

    std::string string(const ojson& s) {
        size_t min = s.value("minLength", size_t{0});
        auto max_it = s.find("maxLength");
        if (min == 0 && (max_it == s.end() || !max_it->is_number_integer())) return "string";
        std::string rep = "{" + std::to_string(min) + ",";
        if (max_it != s.end() && max_it->is_number_integer()) {
            if (max_it->get<size_t>() < min) throw InvalidSchema("minLength is greater than maxLength");
            rep += std::to_string(max_it->get<size_t>());
        }
        return new_rule("\"\\\"\" char" + rep + "} \"\\\"\" space");
    }

    std::string array(const ojson& s) {
        std::string item = s.contains("items") ? visit(s["items"]) : "value";
        size_t min = s.value("minItems", size_t{0});
        std::optional<size_t> max;
        if (auto it = s.find("maxItems"); it != s.end() && it->is_number_integer()) max = it->get<size_t>();
        if (max && *max < min) throw InvalidSchema("minItems is greater than maxItems");
        if (max && *max == 0) return new_rule("\"[\" space \"]\" space");
        std::string more = "(\",\" space " + item + ")";
        // Repeticiones del resto tras el primer elemento
        size_t lo = min > 0 ? min - 1 : 0;
        if (!max && lo == 0) more += "*";
        else more += "{" + std::to_string(lo) + "," + (max ? std::to_string(*max - 1) : "") + "}";
        std::string body = item + " " + more;
        if (min == 0) body = "(" + body + ")?";
        return new_rule("\"[\" space " + body + " \"]\" space");
    }

    // Propiedades en el orden del esquema; las opcionales pueden faltar. Para que las comas cuadren se usan dos
    // familias de reglas: A_i (aun no se ha escrito ninguna propiedad) y B_i (ya hay alguna: la siguiente lleva coma).
    std::string object(const ojson& s) {
        auto pit = s.find("properties");
        if (pit == s.end() || !pit->is_object() || pit->empty()) {
            if (s.value("additionalProperties", ojson(true)) == ojson(false))
                return new_rule("\"{\" space \"}\" space");
            return "object_any";
        }
        std::vector<std::string> names, values;
        std::vector<bool> required;
        auto req = s.value("required", ojson::array());
        for (auto& [name, sub] : pit->items()) {
            names.push_back(name);
            values.push_back(visit(sub));
            bool r = false;
            for (auto& x : req)
                if (x.is_string() && x.get<std::string>() == name) r = true;
            required.push_back(r);
        }
        const size_t n = names.size();
        std::vector<std::string> kv(n);
        for (size_t i = 0; i < n; ++i) kv[i] = quote(ojson(names[i]).dump()) + " space \":\" space " + values[i];

        // Reglas creadas solo cuando se usan (memo). "" es la produccion vacia.
        std::vector<std::string> A(n + 1), B(n + 1);
        A[n] = B[n] = "\"\"";
        std::function<std::string(size_t)> getA, getB;
        getB = [&](size_t k) -> std::string {
            if (!B[k].empty()) return B[k];
            std::string with_comma = "\",\" space " + kv[k] + " " + getB(k + 1);
            return B[k] = new_rule(required[k] ? with_comma : with_comma + " | " + getB(k + 1));
        };
        getA = [&](size_t k) -> std::string {
            if (!A[k].empty()) return A[k];
            std::string first = kv[k] + " " + getB(k + 1);
            return A[k] = new_rule(required[k] ? first : first + " | " + getA(k + 1));
        };
        getA(0);
        return new_rule("\"{\" space " + A[0] + " \"}\" space");
    }

    const ojson& root_;
    std::vector<std::string> rules_;
    std::map<std::string, std::string> refs_;
};

}  // namespace

std::string json_schema_to_ebnf(const ojson& schema) {
    try {
        return Builder(schema).build();
    } catch (const nlohmann::json::exception& e) {  // p. ej. "minLength": "3"
        throw InvalidSchema(std::string("invalid format schema: ") + e.what());
    }
}

std::string json_object_ebnf() { return std::string("root ::= object_any\n") + kBase; }

}  // namespace ovs
