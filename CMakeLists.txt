cmake_minimum_required(VERSION 3.20)
project(openvino_serve VERSION 0.3.4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# OpenVINO GenAI: por defecto se usa el archivo oficial descomprimido en third_party/openvino_genai
# (ver scripts/fetch_openvino_genai.sh). Se puede sobreescribir con -DOpenVINOGenAI_DIR=...
set(OV_GENAI_ROOT "${CMAKE_SOURCE_DIR}/third_party/openvino_genai" CACHE PATH "Raiz del paquete OpenVINO GenAI")
list(APPEND CMAKE_PREFIX_PATH "${OV_GENAI_ROOT}/runtime/cmake")
find_package(OpenVINOGenAI REQUIRED)

include(FetchContent)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.26.0.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
# stb_image (solo cabecera) para decodificar las imagenes PNG/JPEG que llegan en base64.
FetchContent_Declare(stb
  URL https://github.com/nothings/stb/archive/2c980bb59875b0d32144a71867fbdebb2f77cd20.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(httplib json stb)

add_executable(ov-serve
  src/main.cpp
  src/model_registry.cpp
  src/engine.cpp
  src/api.cpp
  src/util.cpp
  src/output_parser.cpp
  src/image.cpp
  src/json_grammar.cpp
  src/banner.cpp)

# Version: la fuente unica es project(VERSION ...). El commit de git se actualiza en cada build.
set(OVS_VERSION_HPP "${CMAKE_BINARY_DIR}/generated/version.hpp")
add_custom_target(ovs_version
  COMMAND ${CMAKE_COMMAND} -DOVS_VERSION=${PROJECT_VERSION} -DSRC=${CMAKE_SOURCE_DIR}
          -DOUT=${OVS_VERSION_HPP} -P ${CMAKE_SOURCE_DIR}/cmake/version.cmake
  BYPRODUCTS ${OVS_VERSION_HPP}
  COMMENT "Generando version.hpp")
add_dependencies(ov-serve ovs_version)
target_include_directories(ov-serve PRIVATE "${CMAKE_BINARY_DIR}/generated")
target_include_directories(ov-serve SYSTEM PRIVATE "${stb_SOURCE_DIR}")

target_link_libraries(ov-serve PRIVATE
  openvino::genai
  httplib::httplib
  nlohmann_json::nlohmann_json)

target_compile_options(ov-serve PRIVATE -Wall -Wextra)
# `curl -d` manda Content-Type application/x-www-form-urlencoded y cpp-httplib limita esos cuerpos a 8 KB
# (413). Ollama acepta cualquier tamano: imagenes en base64, documentos para embeddings, chats largos.
target_compile_definitions(ov-serve PRIVATE CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1073741824)
# Permite ejecutar el binario sin setupvars.sh
set_target_properties(ov-serve PROPERTIES
  BUILD_RPATH "${OV_GENAI_ROOT}/runtime/lib/intel64;${OV_GENAI_ROOT}/runtime/3rdparty/tbb/lib")
