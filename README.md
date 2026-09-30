# ov-serve

Servidor local en C++ que expone la **API de Ollama** (y la de OpenAI) usando **OpenVINO GenAI** como motor
de inferencia. Objetivo: explorar si puede reemplazar a Ollama en máquinas Intel (CPU / iGPU / NPU).

Clientes que hablan con Ollama (`ollama` CLI, Open WebUI, Continue, LangChain, etc.) pueden apuntar a este
servidor sin cambios: escucha por defecto en `127.0.0.1:11434`.

## Estado

| Endpoint | Estado |
|---|---|
| `GET /`, `HEAD /`, `GET /api/version` | ✅ |
| `GET /api/tags` (= `ollama list`) | ✅ |
| `GET /api/ps` (= `ollama ps`) | ✅ |
| `POST /api/show` | ✅ (metadatos mínimos) |
| `POST /api/generate` (stream NDJSON / no stream, `system`, `raw`, `options`, `keep_alive`) | ✅ |
| `POST /api/chat` (stream NDJSON / no stream) | ✅ texto; ❌ imágenes, tools |
| `GET /v1/models`, `POST /v1/chat/completions` (SSE) | ✅ |
| `/api/pull`, `/api/create`, `/api/delete`, `/api/copy`, `/api/push` | ❌ 501 |
| `/api/embed`, `/api/embeddings` | ❌ 501 (GenAI tiene `TextEmbeddingPipeline`) |

`ollama run <modelo>` funciona contra este servidor.

## Modelos

Se descubren automáticamente al arrancar y en cada petición:

1. **OpenVINO IR** — `models/<nombre>/openvino_model.xml` (+ tokenizer/detokenizer IR). Es el formato
   nativo y el más rápido. Se pueden bajar ya convertidos de la organización
   [OpenVINO en Hugging Face](https://huggingface.co/OpenVINO):
   ```sh
   scripts/pull_hf.sh OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov qwen2.5-1.5b-int4
   ```
   o convertir cualquier modelo HF con `optimum-cli export openvino --weight-format int4 ...`.
2. **GGUF** — `models/<nombre>.gguf`.
3. **Almacén de Ollama** — lee `~/.ollama/models/manifests` y carga directamente los blobs GGUF
   (ej. `qwen2.5-coder:7b`). Soporte experimental de GenAI: solo algunas arquitecturas
   (llama, qwen2, qwen3…) y cuantizaciones (Q4_0, Q4_1, Q4_K, Q8_0, F16).

Si el nombre existe en `models/` y en Ollama, gana `models/`.

## Compilar

Requisitos: CMake ≥ 3.20, compilador C++20, conexión a internet (FetchContent baja cpp-httplib y nlohmann/json).

```sh
scripts/fetch_openvino_genai.sh     # descarga OpenVINO GenAI 2026.4 en third_party/ (~140 MB)
cmake -S . -B build
cmake --build build -j
./build/ov-serve --help
```

El binario lleva RPATH al paquete de `third_party/`, no hace falta `setupvars.sh`.

## Uso

```sh
./build/ov-serve                         # CPU, puerto 11434, modelos en ./models + Ollama
./build/ov-serve --device GPU            # iGPU Intel (ver abajo)
./build/ov-serve --port 11435 --no-ollama

ollama list
ollama run qwen2.5-1.5b-int4 "hola"
curl localhost:11434/api/chat -d '{"model":"qwen2.5-1.5b-int4","messages":[{"role":"user","content":"hola"}]}'
curl localhost:11434/v1/chat/completions -d '{"model":"qwen2.5-1.5b-int4","messages":[{"role":"user","content":"hola"}]}'
```

Opciones de Ollama soportadas en `options`: `num_predict`, `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`.

## Arquitectura

```
src/main.cpp            CLI, arranque del servidor HTTP (cpp-httplib, thread pool)
src/api.cpp             rutas /api/* (Ollama, NDJSON) y /v1/* (OpenAI, SSE)
src/engine.cpp          ov::genai::LLMPipeline: carga perezosa, keep_alive, 1 modelo a la vez,
                        mapeo de opciones -> GenerationConfig, streaming por callback, métricas
src/model_registry.cpp  descubrimiento de modelos (IR, GGUF, almacén de Ollama)
```

- Las peticiones se **serializan** (un `LLMPipeline` no es thread-safe). Para concurrencia real el siguiente
  paso es `ov::genai::ContinuousBatchingPipeline` (lo que usa OpenVINO Model Server).
- La plantilla de chat la aplica GenAI (Jinja del `tokenizer_config.json` o del GGUF), no los templates Go de Ollama.
- Las métricas (`prompt_eval_count`, `eval_duration`, ...) salen de `PerfMetrics` de GenAI.

## GPU Intel (Iris Xe) / NPU

OpenVINO trae el plugin GPU, pero en esta máquina solo ve `CPU` porque falta el runtime de cómputo y
permisos sobre `/dev/dri/renderD128`:

```sh
sudo apt install intel-opencl-icd libze-intel-gpu1   # runtime OpenCL / Level Zero de Intel
sudo usermod -aG render $USER                          # cerrar sesión y volver a entrar
python3 -c "import openvino as ov; print(ov.Core().available_devices)"   # debe listar GPU
```

## Resultados iniciales (i7-1165G7, 4 núcleos, solo CPU, 2026-09-30)

Qwen2.5-Coder 7B, prompt corto (~45 tokens), 100 tokens máx., en caliente:

| Servidor | Formato | Generación | Prompt | Carga en frío |
|---|---|---|---|---|
| Ollama 0.32.5 | GGUF Q4_K_M (4.7 GB) | **6.4 tok/s** | 34 tok/s (248 con caché de prefijo) | 3.7 s |
| ov-serve | OpenVINO IR int4 (4.2 GB) | 5.6 tok/s | 189 tok/s | 8.7 s |
| ov-serve | mismo GGUF de Ollama | 3.5 tok/s | 54 tok/s | 44 s (conversión) |

Qwen2.5 1.5B int4 IR en ov-serve: ~27 tok/s de generación, ~300 tok/s de prompt.

Conclusiones:
- En CPU pura, OpenVINO IR int4 queda cerca de Ollama (~12 % menos en generación) y muy por encima en
  procesamiento de prompt en frío. La primera inferencia tras cargar es lenta (compilación): conviene un warm-up.
- Cargar GGUF de Ollama funciona pero no es competitivo (conversión lenta, pesos descuantizados).
  Para reemplazar Ollama hay que usar modelos IR.
- La ventaja real de OpenVINO debería estar en la **iGPU Iris Xe / NPU**, que Ollama no aprovecha en Intel.
  Pendiente de medir cuando se instale el runtime GPU.
