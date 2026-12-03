#pragma once

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace ovs {

class InvalidSchema : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Convierte un esquema JSON en una gramatica EBNF (formato de xgrammar, regla raiz "root"), como hace Ollama
// con llama.cpp en vez de usar el modo json_schema de xgrammar:
//  - los espacios entre elementos estan acotados ("" | " " | "\n" + hasta 20 espacios/tabuladores): con
//    espacios libres un modelo con muestreo puede quedarse emitiendo espacios hasta num_predict;
//  - las propiedades se generan en el orden del esquema (por eso se recibe ordered_json).
// Admite type (y listas de tipos), properties/required, items/minItems/maxItems, enum, const, anyOf/oneOf,
// $ref a #/$defs y #/definitions, minLength/maxLength. Lo que no entiende lo acepta como cualquier valor JSON.
std::string json_schema_to_ebnf(const nlohmann::ordered_json& schema);

// Gramatica de format:"json": cualquier objeto JSON, con los mismos espacios acotados.
std::string json_object_ebnf();

}  // namespace ovs
