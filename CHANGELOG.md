# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versionado [SemVer](https://semver.org/lang/es/).
La versión se define en un solo lugar: `project(openvino_serve VERSION x.y.z)` en `CMakeLists.txt`.

## [Sin publicar]

### Añadido
- Peticiones simultáneas con modelos OpenVINO IR (texto y multimodales): continuous batching con
  `ContinuousBatchingPipeline`. En CPU, 4 peticiones a la vez generan ~3.4 veces más tokens por segundo en total
  que de una en una, y cada una va casi tan rápida como sola.
- `--parallel <n>` (`OVS_NUM_PARALLEL`, 4): peticiones generando a la vez; las demás esperan por orden de llegada.
- `--kv-cache <GB>` (`OVS_KV_CACHE`, 4): caché KV con prefix caching; recuerda varias conversaciones (un agente
  que vuelve tras otra petición no recalcula su prompt: 33 s -> 0.4 s con ~1800 tokens).

### Corregido
- Compilar en una máquina sin `libOpenCL.so.1` (p. ej. Debian 13 recién instalado) fallaba al enlazar con
  `undefined reference to clCreateBuffer...`: OpenVINO GenAI depende de ella también en CPU. CMake la comprueba
  al configurar y dice qué paquete instalar (`ocl-icd-libopencl1` / `ocl-icd`); el README la incluye en los requisitos.
- Llamadas a herramientas de Qwen3-Coder (`<function=...><parameter=...>`, formato XML): antes se perdían porque se
  leían como JSON de Hermes. Los valores se convierten al tipo que declara el esquema de la herramienta.
- Mistral v0.3 (`[TOOL_CALLS] [...]`): ahora declara `tools` y sus llamadas se reconocen, también varias seguidas y
  en streaming. Antes daba 400 "does not support tools". Se generan los ids de 9 caracteres que exige su plantilla.
- El token de fin ya no aparece como texto (`</s>`) en los modelos que conservan los tokens especiales.

### Cambiado
- Un cambio de modelo espera a que terminen las peticiones en curso, con turno justo. Los GGUF siguen de uno en uno.
- El prompt se construye con la plantilla de chat del tokenizador y se envía tokenizado (prompt_eval_count exacto).
- `scripts/fetch_openvino_genai.sh` elige el paquete de OpenVINO GenAI según la glibc del sistema (Ubuntu 26/24/22/20
  o RHEL 8) en vez de fijar el de Ubuntu 26; CMake explica cómo descargarlo si falta.

### Documentación
- README: guía para compilar desde un clon del repo (requisitos, clonar, descargar OpenVINO, compilar, probar,
  problemas frecuentes).
- README: pasos para instalar esta versión desde cero en otra máquina (URL del repo, requisitos de memoria,
  prueba de peticiones simultáneas) y para actualizar una instalación existente.

## [0.6.0] - 2026-10-04

ov-serve ya no necesita Ollama para nada: descarga, lista y borra modelos por sí mismo.

### Añadido
- `ov-serve list` (o `ls`): como `ollama list` (nombre, id, tamaño, fecha) más las capacidades de cada modelo; con
  `--ollama`, una columna SOURCE distingue la carpeta de modelos del almacén de Ollama.
- `ov-serve rm <modelo>...`: como `ollama rm`. No borra modelos del almacén de Ollama.
- `ov-serve serve [opciones]`, alias del servidor como `ollama serve`. Un comando desconocido da error.
- `--help` lista todos los comandos y opciones.

### Cambiado
- README reorganizado: inicio rápido, referencia de comandos y opciones (con su equivalente en Ollama), uso del
  servidor con ejemplos, modelos y descargas, compilar e instalar.

## [0.5.0] - 2026-10-04

`pull`: descargar modelos ya convertidos sin Ollama ni Python, como `ollama pull`.

### Añadido
- `ov-serve pull <modelo> [--dry-run]` y `POST /api/pull` (con progreso NDJSON como Ollama: `ollama pull` funciona
  contra ov-serve). Un nombre de Ollama (`qwen3:8b`, `qwen2.5-coder:7b`, `qwen3:8b-int8`) se traduce a un repo de
  huggingface.co/OpenVINO; `hf.co/<org>/<repo>` descarga ese repo. Descarga fijando el commit, reanudable, con
  SHA-256 por archivo, en `.partial/` hasta terminar; repetirlo actualiza o confirma que está al día. No pisa
  carpetas que no haya creado `pull`. `HF_TOKEN` para repos privados o con licencia.
- `DELETE /api/delete` (= `ollama rm`): borra el modelo de la carpeta de modelos (lo descarga antes si estaba
  cargado).
- La carpeta de modelos admite `hf.co/<org>/<repo>` (tres niveles).

### Cambiado
- Se enlaza OpenSSL (`libssl-dev` para compilar). cpp-httplib sigue siendo solo el servidor: su cliente recodifica
  la query y rompe las URL firmadas de la CDN de Hugging Face, así que `pull` usa un cliente HTTPS propio.
- SIGPIPE se ignora: escribir en una conexión cerrada ya no puede terminar el proceso.

## [0.4.0] - 2026-10-04

Instalable: `ov-serve` se puede ejecutar desde cualquier carpeta y por cualquier usuario.

### Cambiado
- La carpeta de modelos por defecto es `~/.ov-serve/models` (antes `./models`, relativa al directorio actual).
  `OVS_MODELS` y `--models-dir` siguen teniendo prioridad. `scripts/pull_hf.sh` y `scripts/convert.sh` guardan en
  la misma carpeta. Para seguir usando los modelos del repo: `ln -s <repo>/models ~/.ov-serve/models`.
- El banner indica si la carpeta de modelos no existe todavía.
- El binario se enlaza con DT_RPATH: las dependencias de OpenVINO (libtbb) salen siempre del paquete y no del
  sistema.

### Añadido
- Reglas de `cmake --install` y `scripts/install.sh`: binario en `<prefijo>/bin` y runtime de OpenVINO en
  `<prefijo>/lib/ov-serve` (por defecto `~/.local`; `--prefix /usr/local` para todos los usuarios, `--pull` para
  actualizar a la última versión de la rama, `--npu`, `--uninstall`).

## [0.3.5] - 2026-10-03

### Corregido
- Gemma 4 escribía algunas etiquetas HTML como `�` (U+FFFD): `<body>`, `</div>`, `<html>`, `<span>`, `<code>`,
  `</sub>`, `</sup>`... El detokenizador de openvino_tokenizers (ByteFallback) toma cualquier token de 6
  caracteres `<xxxx>` por un byte `<0xHH>`. Al cargar el modelo se detectan esos tokens (10 en gemma4-e4b) y el
  streamer los emite tal cual, en `content` y en los argumentos de las llamadas. Detectado por ov-client.

## [0.3.4] - 2026-10-03

### Corregido
- `keep_alive` con duraciones compuestas de Go (`"1h30m"`) se leía como 1 segundo y el modelo se descargaba
  enseguida. Ahora se admiten `h`, `m`, `s`, `ms`, `us`, `ns`, decimales (`"1.5h"`) y combinaciones; lo que no se
  entiende usa el valor por defecto.
- Peticiones con un cuerpo que no es un objeto JSON o con campos de tipo inesperado (`"model": 5`,
  `"stream": null`) devolvían un 500 vacío; ahora dan 400 con `{"error": ...}`, como Ollama. `/api/show` sin
  modelo responde 400 `model is required`.
- Un `format` no válido se detectaba tras cargar el modelo y, con streaming, llegaba como HTTP 200 con una línea
  de error. Ahora es un 400 antes de cargar. `minItems` > `maxItems` y `minLength` > `maxLength` llegaban a
  xgrammar como gramática inválida.
- Durante una generación larga el modelo de embeddings no se descargaba al vencer su `keep_alive`.
- `--port abc` u `OVS_PORT` no numérico abortaba el proceso con una excepción sin capturar.

### Eliminado
- Código sin uso: `Engine::unload()` y `OutputParser::Delta::empty()`.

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
