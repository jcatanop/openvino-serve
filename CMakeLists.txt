cmake_minimum_required(VERSION 3.20)
project(openvino_serve VERSION 0.6.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# OpenVINO GenAI: por defecto se usa el archivo oficial descomprimido en third_party/openvino_genai
# (ver scripts/fetch_openvino_genai.sh). Se puede sobreescribir con -DOpenVINOGenAI_DIR=...
set(OV_GENAI_ROOT "${CMAKE_SOURCE_DIR}/third_party/openvino_genai" CACHE PATH "Raiz del paquete OpenVINO GenAI")
if(NOT OpenVINOGenAI_DIR AND NOT EXISTS "${OV_GENAI_ROOT}/runtime/cmake")
  message(FATAL_ERROR "No se encuentra OpenVINO GenAI en ${OV_GENAI_ROOT}. Descargalo con "
                      "scripts/fetch_openvino_genai.sh o indica otra ruta con -DOV_GENAI_ROOT=...")
endif()
list(APPEND CMAKE_PREFIX_PATH "${OV_GENAI_ROOT}/runtime/cmake")
find_package(OpenVINOGenAI REQUIRED)
# libopenvino_genai.so enlaza con libOpenCL.so.1 (cargador ICD) aunque solo se use la CPU, y el paquete no la trae:
# sin ella el enlace falla con "undefined reference to clCreateBuffer...". Se comprueba aqui con un mensaje claro.
find_library(OVS_OPENCL_LIB NAMES libOpenCL.so.1 OpenCL)
if(NOT OVS_OPENCL_LIB)
  message(FATAL_ERROR "Falta libOpenCL.so.1, que necesita OpenVINO GenAI (tambien en CPU). Instalala con:\n"
                      "  sudo apt install ocl-icd-libopencl1     # Debian / Ubuntu\n"
                      "  sudo dnf install ocl-icd                # Fedora / RHEL")
endif()

include(FetchContent)
# OpenSSL: cliente HTTPS propio de `ov-serve pull` / /api/pull (Hugging Face) y hashes de las descargas.
# cpp-httplib solo hace de servidor HTTP: su cliente recodifica la query y rompe las URL firmadas de la CDN.
find_package(OpenSSL REQUIRED)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_REQUIRE_OPENSSL OFF CACHE BOOL "" FORCE)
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
  src/banner.cpp
  src/pull.cpp
  src/cli.cpp)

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
  nlohmann_json::nlohmann_json
  OpenSSL::SSL
  OpenSSL::Crypto)

target_compile_options(ov-serve PRIVATE -Wall -Wextra)
# `curl -d` manda Content-Type application/x-www-form-urlencoded y cpp-httplib limita esos cuerpos a 8 KB
# (413). Ollama acepta cualquier tamano: imagenes en base64, documentos para embeddings, chats largos.
target_compile_definitions(ov-serve PRIVATE CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1073741824)
# Permite ejecutar el binario sin setupvars.sh. Instalado (cmake --install / scripts/install.sh) busca el runtime
# de OpenVINO en <prefijo>/lib/ov-serve. Se usa DT_RPATH (no RUNPATH) porque tambien vale para las dependencias de
# las librerias y de los plugins que OpenVINO carga con dlopen (libtbb...): con RUNPATH tomarian las del sistema.
target_link_options(ov-serve PRIVATE "LINKER:--disable-new-dtags")
set_target_properties(ov-serve PROPERTIES
  BUILD_RPATH "${OV_GENAI_ROOT}/runtime/lib/intel64;${OV_GENAI_ROOT}/runtime/3rdparty/tbb/lib"
  INSTALL_RPATH "\$ORIGIN/../lib/ov-serve")

# --- Instalacion: <prefijo>/bin/ov-serve + <prefijo>/lib/ov-serve (solo lo que usa ov-serve del runtime) ---
option(OVS_INSTALL_NPU "Instalar tambien el plugin NPU de OpenVINO (unos 160 MB)" OFF)
set(OVS_RUNTIME_LIB "${OV_GENAI_ROOT}/runtime/lib/intel64")
install(TARGETS ov-serve RUNTIME DESTINATION bin)
install(DIRECTORY "${OVS_RUNTIME_LIB}/" DESTINATION lib/ov-serve
  FILES_MATCHING
    PATTERN "libopenvino.so*"
    PATTERN "libopenvino_genai.so*"
    PATTERN "libopenvino_tokenizers.so"
    PATTERN "libopenvino_ir_frontend.so*"
    PATTERN "libopenvino_gguf_frontend.so*"
    PATTERN "libopenvino_intel_cpu_plugin.so"
    PATTERN "libopenvino_intel_gpu_plugin.so"
    PATTERN "libopenvino_auto_plugin.so"
    PATTERN "libopenvino_auto_batch_plugin.so"
    PATTERN "libopenvino_hetero_plugin.so"
    PATTERN "cache.json"
    PATTERN "pkgconfig" EXCLUDE)
if(OVS_INSTALL_NPU)
  install(DIRECTORY "${OVS_RUNTIME_LIB}/" DESTINATION lib/ov-serve
    FILES_MATCHING PATTERN "libopenvino_intel_npu*" PATTERN "pkgconfig" EXCLUDE)
endif()
install(DIRECTORY "${OV_GENAI_ROOT}/runtime/3rdparty/tbb/lib/" DESTINATION lib/ov-serve
  FILES_MATCHING PATTERN "lib*.so*" PATTERN "cmake" EXCLUDE PATTERN "pkgconfig" EXCLUDE)
