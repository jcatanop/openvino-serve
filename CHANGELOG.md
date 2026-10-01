# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versionado [SemVer](https://semver.org/lang/es/).
La versión se define en un solo lugar: `project(openvino_serve VERSION x.y.z)` en `CMakeLists.txt`.

## [0.3.3] - 2026-10-01

### Corregido
- `format` con esquema JSON: el modo `json_schema` de xgrammar admite espacios en blanco sin límite y, con la
  semilla aleatoria, Gemma 4 podía quedarse emitiendo tabuladores hasta `num_predict` (JSON sin cerrar). Ahora el
  esquema se convierte en una gramática EBNF propia, como hace Ollama, con los espacios acotados.
- Las propiedades de `format` salían en orden alfabético (el JSON se parseaba con claves ordenadas) en vez de en
  el orden del esquema.

## [0.3.2] - 2026-10-01

### Cambiado
- Llamadas a herramientas en texto con JSON roto: ya no se cierra la cadena en el salto de línea (convertía
  una salida rota en un archivo truncado que parecía correcto). Ahora solo se escapan los saltos de línea y
  tabuladores literales dentro de las cadenas; si el JSON sigue sin cerrar, la respuesta se queda en `content`
  para que el cliente pida repetirla. Propuesto por ov-client.

## [0.3.1] - 2026-10-01

### Corregido
- Sin `options.seed` la generación usaba siempre la semilla 0 de GenAI: con muestreo, la misma petición daba la
  misma respuesta y un fallo del modelo se repetía idéntico en cada reintento. Ahora la semilla es aleatoria
  (como en Ollama).
- Llamadas a herramientas escritas como texto `{"tool_calls":[{"name":..,"arguments":..}]}` (Gemma 4) o con
  `{"function":{...}}` no se reconocían. Además, si el modelo deja una cadena sin cerrar antes de un salto de
  línea literal, se cierra ahí en vez de devolver el JSON roto como texto (revertido en 0.3.2).

### Añadido
- `OVS_LOG_RAW=1`: registra en stderr la salida en crudo de cada generación.

## [0.3.0] - 2026-09-30

Embeddings para la búsqueda por significado (RAG) de los clientes.

### Añadido
- Embeddings: `POST /api/embed` (`input` cadena o lista, `truncate`, `dimensions`, `keep_alive`), la API antigua
  `/api/embeddings` y `/v1/embeddings` de OpenAI, con `TextEmbeddingPipeline`. Los modelos de embeddings se
  detectan solos, declaran `capabilities: ["embedding"]` y se cargan en un hueco propio, a la vez que el de chat.
  `/api/ps` lista los dos. `model_info` incluye `<arquitectura>.embedding_length`.
- Modelo recomendado: `qwen3-embedding:0.6b` (`OpenVINO/Qwen3-Embedding-0.6B-int8-ov`, multilingüe).

### Corregido
- Cuerpos de más de 8 KB enviados con `curl -d` (Content-Type `application/x-www-form-urlencoded`) daban 413.

## [0.2.0] - 2026-09-30

Compatibilidad con Ollama para agentes: herramientas, salida estructurada, razonamiento y visión.

### Añadido
- `tools` en `/api/chat` y `/v1/chat/completions`: las herramientas llegan a la plantilla de chat y la salida
  del modelo se convierte en `tool_calls` (formatos Hermes/Qwen y Gemma 4, más JSON suelto con nombre declarado).
  Se aceptan turnos `assistant` con `tool_calls` y `role:"tool"`. 400 si la plantilla no admite tools.
- `format` (`"json"` o esquema JSON) en `/api/chat` y `/api/generate`, y `response_format` en OpenAI, con
  `StructuredOutputConfig` de GenAI.
- `think`: activa/desactiva el razonamiento (`enable_thinking`) y lo devuelve en `message.thinking`; 400 si el
  modelo no razona.
- Imágenes en modelos multimodales (`VLMPipeline`): `images` en `/api/chat` y `/api/generate`, e `image_url`
  (data URL) en `/v1/chat/completions`. Se decodifican con stb_image. 400 si el modelo no es multimodal o la
  imagen no es válida.
- `/api/show`: `capabilities` reales (`completion`, `tools`, `thinking`, `vision`), `details.parameter_size`
  y `quantization_level` calculados de los pesos del IR, y en `model_info` `general.architecture`,
  `general.parameter_count` y `<arquitectura>.context_length`. `/api/tags` incluye también `capabilities`.

### Corregido
- Un segundo ov-serve en el mismo puerto arrancaba sin error y se repartía las peticiones con el primero
  (cpp-httplib usa `SO_REUSEPORT` por defecto). Ahora falla con "No se pudo escuchar", como Ollama.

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
