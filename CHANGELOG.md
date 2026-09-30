# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versionado [SemVer](https://semver.org/lang/es/).
La versión se define en un solo lugar: `project(openvino_serve VERSION x.y.z)` en `CMakeLists.txt`.

## [Sin publicar]

### Cambiado
- `/api/chat` y `/api/generate` devuelven 400 en vez de ignorar `tools`, `format` e `images`
  (aún no soportados); `/v1/chat/completions` hace lo mismo con `tools`.

### Añadido
- `/api/show`: `model_info` incluye `general.architecture` y `<arquitectura>.context_length`.

## [0.1.0] - 2026-09-30

Primera versión funcional.

### Añadido
- Servidor HTTP en C++20 (cpp-httplib) sobre OpenVINO GenAI 2026.4.
- API compatible con Ollama: `/api/generate` y `/api/chat` (streaming NDJSON), `/api/tags`, `/api/ps`,
  `/api/show`, `/api/version`. El CLI oficial `ollama` funciona contra el servidor.
- API compatible con OpenAI: `/v1/chat/completions` (streaming SSE) y `/v1/models`.
- Modelos OpenVINO IR en `models/`, con nombres estilo Ollama y un nivel de namespace (`batiai/gemma4-e4b:q4`).
- Modelos multimodales (VLM) cargados con `VLMPipeline`, solo entrada de texto.
- GGUF: archivos `.gguf` en `models/` y, con `--ollama`, los modelos del almacén local de Ollama.
- Dispositivos CPU y GPU Intel (`--device`), caché de compilación, `keep_alive`, un modelo cargado a la vez.
- Banner de bienvenida con versión, dispositivos disponibles, modelos y tips; `--version`.
- Scripts: `fetch_openvino_genai.sh`, `pull_hf.sh` (IR de Hugging Face), `convert.sh` (optimum-intel con
  límite de RAM), `bench.sh` (benchmark comparable con Ollama).

### Limitaciones conocidas
- Sin `/api/embed`, `/api/pull`, `/api/create`, `/api/delete`; sin imágenes ni tools en el chat.
- Las peticiones se atienden de una en una (sin continuous batching).
