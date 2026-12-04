# ov-serve

Servidor local en C++ que expone la **API de Ollama** (y la de OpenAI) usando **OpenVINO GenAI** como motor
de inferencia. Objetivo: explorar si puede reemplazar a Ollama en máquinas Intel (CPU / iGPU / NPU; esta máquina no tiene NPU).

Clientes que hablan con Ollama (`ollama` CLI, Open WebUI, Continue, LangChain, etc.) pueden apuntar a este
servidor sin cambios: escucha por defecto en `127.0.0.1:11434`.

## Inicio rápido

En una máquina nueva (Linux x86_64; requisitos y detalles en «Compilar e instalar»):

```sh
# 0. Requisitos (Debian / Ubuntu; en Fedora: sudo dnf install gcc-c++ make cmake git curl openssl-devel ocl-icd)
sudo apt install build-essential cmake git curl libssl-dev ocl-icd-libopencl1

# 1. Clonar, compilar e instalar (una vez)
git clone https://github.com/jcatanop/openvino-serve.git && cd openvino-serve
scripts/fetch_openvino_genai.sh && scripts/install.sh     # deja ov-serve en ~/.local/bin
ov-serve --version                                         # si install.sh terminó bien pero no lo encuentra:
                                                           #   export PATH="$HOME/.local/bin:$PATH"

# 2. Descargar un modelo ya convertido a OpenVINO (de Hugging Face)
ov-serve pull qwen3:8b                                     # ~5 GB; para probar rápido: qwen3:1.7b

# 3. Arrancar el servidor (CPU, 127.0.0.1:11434)
ov-serve

# 4. Usarlo desde otra terminal, con cualquier cliente de Ollama u OpenAI
curl localhost:11434/api/chat -d '{"model":"qwen3:8b","stream":false,"messages":[{"role":"user","content":"hola"}]}'
```

No hace falta tener Ollama instalado: `ov-serve` descarga, lista y borra modelos por sí mismo, y el servidor
habla la API de Ollama con cualquier cliente. Si Ollama ya está en marcha en esa máquina, ocupa el puerto 11434:
arranca ov-serve con `--port 11500` o para Ollama.

¿Ya tenías una versión anterior instalada? Ver «Actualizar una instalación existente».

## Comandos

| Comando | Qué hace | Equivale a |
|---|---|---|
| `ov-serve` o `ov-serve serve [opciones]` | Arranca el servidor (API de Ollama en `/api/*` y de OpenAI en `/v1/*`) | `ollama serve` |
| `ov-serve pull <modelo> [--dry-run]` | Descarga un modelo OpenVINO IR de Hugging Face (ver «Descargar modelos») | `ollama pull` |
| `ov-serve list` (o `ls`) | Lista los modelos: nombre, id, tamaño, fecha y capacidades | `ollama list` |
| `ov-serve rm <modelo>...` | Borra modelos de la carpeta de modelos | `ollama rm` |
| `ov-serve --version` / `--help` | Versión (con el commit) / ayuda | `ollama -v` / `ollama --help` |

```sh
$ ov-serve list
NAME                    ID              SIZE      MODIFIED       CAPABILITIES
qwen2.5-coder:7b        458b9d0f9c59    4.5 GB    4 days ago     completion, tools
qwen3-embedding:0.6b    489b98f331c5    642.5 MB  3 days ago     embedding
```

- `pull`, `list` y `rm` trabajan directamente sobre la carpeta de modelos: no necesitan el servidor arrancado.
  El servidor ve los cambios en la siguiente petición. Si borras con `ov-serve rm` un modelo que el servidor
  tiene cargado, lo sigue usando hasta descargarlo (por `keep_alive`); `DELETE /api/delete` lo descarga antes.
- `rm` no borra los modelos del almacén de Ollama (`--ollama`): eso se hace con Ollama.
- Para chatear y ver los modelos cargados no hay comando propio: se usa la API (abajo), un cliente
  (Open WebUI, ov-client…) o, si lo tienes, el CLI de Ollama apuntando a ov-serve.

### Opciones

| Opción | Comandos | Por defecto | Variable de entorno |
|---|---|---|---|
| `--models-dir <dir>` | todos | `~/.ov-serve/models` | `OVS_MODELS` |
| `--ollama` | todos | desactivado: incluye los GGUF de `~/.ollama/models` (lentos en OpenVINO) | |
| `--ollama-dir <dir>` | todos | como `--ollama`, con otro almacén | |
| `--dry-run` | `pull` | muestra repo, archivos y destino sin descargar | |
| `--host <ip>` | servidor | `127.0.0.1` | `OVS_HOST` |
| `--port <n>` | servidor | `11434` | `OVS_PORT` |
| `--device <dev>` | servidor | `CPU` (`GPU`, `NPU`, `AUTO`; ver «GPU Intel») | `OVS_DEVICE` |
| `--cache-dir <dir>` | servidor | `~/.cache/ov-serve` (modelos compilados: acelera cargas en GPU) | |
| `--keep-alive <seg>` | servidor | `300` (`-1` = no descargar nunca) | |
| `--num-predict <n>` | servidor | `2048` tokens por respuesta si el cliente no indica `num_predict` | |
| `--parallel <n>` | servidor | `4` peticiones generando a la vez (modelos IR); las demás esperan su turno | `OVS_NUM_PARALLEL` |
| `--kv-cache <GB>` | servidor | `4` GB de caché KV para esas peticiones y para recordar conversaciones (`0` = crece según haga falta) | `OVS_KV_CACHE` |
| `--threads <n>` | servidor | `8` hilos HTTP (como mínimo `--parallel` + 4) | |

Otras variables: `HF_TOKEN` (repos privados o con licencia en `pull`), `OVS_LOG_RAW=1` (el servidor escribe en
stderr la salida de cada generación tal como la decodifica GenAI, con los tokens especiales: útil para ver por qué
no se reconoce una llamada a herramienta).

## Usar el servidor

Cualquier cliente de Ollama (Open WebUI, Continue, LangChain, ov-client…) o de OpenAI sirve sin cambios:
apunta a `http://127.0.0.1:11434` (OpenAI: `http://127.0.0.1:11434/v1`).

```sh
# Chat (Ollama). Sin "stream":false la respuesta llega por fragmentos (NDJSON)
curl localhost:11434/api/chat -d '{"model":"qwen3:8b","stream":false,
  "messages":[{"role":"user","content":"Explica qué es OpenVINO en una frase"}]}'

# Completar texto, con opciones
curl localhost:11434/api/generate -d '{"model":"qwen3:8b","prompt":"def fib(n):","stream":false,
  "options":{"temperature":0,"num_predict":100}}'

# Embeddings
curl localhost:11434/api/embed -d '{"model":"qwen3-embedding:0.6b","input":["hola","adiós"]}'

# Modelos disponibles / cargados / detalles
curl localhost:11434/api/tags
curl localhost:11434/api/ps
curl localhost:11434/api/show -d '{"model":"qwen3:8b"}'

# OpenAI
curl localhost:11434/v1/chat/completions -d '{"model":"qwen3:8b","messages":[{"role":"user","content":"hola"}]}'
```

Opciones de Ollama soportadas en `options`: `num_predict`, `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`. Sin `seed` se usa una semilla
aleatoria en cada petición, como Ollama (GenAI usaría siempre la misma). `keep_alive` admite segundos o
duraciones (`"10m"`, `"1h30m"`, `-1`).

### Peticiones simultáneas

Con modelos OpenVINO IR (de texto o multimodales) el servidor atiende varias peticiones a la vez con
**continuous batching** (`ContinuousBatchingPipeline` de GenAI, lo que usa OpenVINO Model Server): en cada paso
genera un token de cada petición activa, leyendo los pesos una sola vez para todas. Generar en CPU está limitado
por el ancho de banda de memoria, así que varias peticiones cuestan casi lo mismo que una. Medido con
`qwen2.5-coder:7b` en CPU (i7-1165G7), 64 tokens por petición:

| Peticiones | Una tras otra (v0.6.0) | A la vez | Tokens/s en total |
|---|---|---|---|
| 1 | 16.8 s | 16.8 s | 3.8 |
| 2 | 33.2 s | 18.0 s | 7.1 |
| 4 | 66.9 s | 19.8 s | 12.9 (×3.4) |

- `--parallel` (4 por defecto) limita cuántas generan a la vez; las demás esperan por orden de llegada. Más
  paralelas dan más tokens/s en total, pero cada respuesta va algo más lenta y el primer token tarda más (los
  prompts se procesan juntos).
- La **caché de prefijos** guarda en la caché KV (`--kv-cache`, 4 GB) los prompts ya procesados: una conversación
  que vuelve, aunque entretanto se hayan atendido otras, no recalcula su historia. Con un system prompt de ~1800
  tokens, el turno de un agente que vuelve tras otra petición pasa de 33 s a 0.4 s (la v0.6.0 solo recordaba la
  última conversación). Con `--kv-cache 0` la caché crece según haga falta, pero solo se aprovecha la última.
- Cada petición tiene su propio analizador de razonamiento y herramientas, su `format`, `options` y semilla; si
  el cliente se desconecta, solo se para la suya.
- Una petición para **otro modelo** espera a que terminen las del modelo cargado y entonces se cambia (un modelo
  de chat en memoria, como Ollama con `OLLAMA_MAX_LOADED_MODELS=1`); mientras espera, no entran peticiones nuevas
  del modelo cargado, así ninguna se queda esperando para siempre. El modelo de embeddings va aparte.
- Los modelos **GGUF** siguen con `LLMPipeline`: una petición a la vez.

### Con el CLI de Ollama (opcional)

Si tienes Ollama instalado, su CLI funciona contra ov-serve con `OLLAMA_HOST`:

```sh
export OLLAMA_HOST=127.0.0.1:11434
ollama run qwen3:8b "hola"     # chat interactivo
ollama ps                      # modelos cargados
ollama list                    # también pull, rm y show, como ov-serve list / pull / rm
```

### Endpoints

| Endpoint | Estado |
|---|---|
| `GET /`, `HEAD /`, `GET /api/version` | ✅ |
| `GET /api/tags` (= `ollama list`) | ✅ (+ `capabilities` por modelo) |
| `GET /api/ps` (= `ollama ps`) | ✅ |
| `POST /api/show` | ✅ (`capabilities`, `parameter_size`, `quantization_level`, `<arch>.context_length`) |
| `POST /api/generate` (stream NDJSON / no stream, `system`, `raw`, `options`, `keep_alive`, `format`, `think`, `images`) | ✅ |
| `POST /api/chat` (stream NDJSON / no stream, `tools`, `format`, `think`, `images`) | ✅ |
| `GET /v1/models`, `POST /v1/chat/completions` (SSE, `tools`, `response_format`, `image_url` en data URL) | ✅ |
| `POST /api/pull` (= `ollama pull`, stream NDJSON con progreso) | ✅ IR ya convertidos de Hugging Face (ver «Descargar modelos») |
| `DELETE /api/delete` (= `ollama rm`) | ✅ borra la carpeta del modelo (no los del almacén de Ollama) |
| `/api/create`, `/api/copy`, `/api/push` | ❌ 501 |
| `POST /api/embed`, `/api/embeddings` (antigua), `/v1/embeddings` | ✅ (`TextEmbeddingPipeline`, `truncate`, `dimensions`) |

### Herramientas, salida estructurada y razonamiento

`capabilities` (en `/api/show` y en cada modelo de `/api/tags`) sale de la plantilla de chat y del tipo de
modelo: `completion` siempre, `tools` si la plantilla admite herramientas, `thinking` si admite razonamiento y
`vision` si es multimodal. `parameter_size` y `quantization_level` se calculan de los `.xml` del IR (sumando
todos los submodelos).

- **`tools`**: se pasan a la plantilla de chat del modelo y su salida se convierte en `message.tool_calls`
  (`arguments` como objeto), igual que Ollama. Formatos reconocidos por la plantilla:
  - Hermes/Qwen: `<tool_call>{...}</tool_call>`.
  - Qwen3-Coder: `<tool_call><function=nombre><parameter=clave>valor</parameter>...</function></tool_call>`, con
    valores en texto (incluso de varias líneas). Los que el esquema de la herramienta declara como `integer`,
    `number`, `boolean`, `object` o `array` se convierten (`True`/`False` incluidos).
  - Mistral v0.3: `[TOOL_CALLS] [{...}, ...]`. Los ids de 9 caracteres que exige su plantilla se generan si el
    cliente no los manda. Si el modelo escribe texto después de las llamadas, va en `content`.
  - Gemma 4: `<|tool_call>call:nombre{...}<tool_call|>`.

  Si el modelo responde
  la llamada como JSON suelto (qwen2.5-coder lo hace a menudo, a veces dentro de ```json; Gemma 4 a veces como
  `{"tool_calls":[...]}`), también se acepta, pero solo si toda la respuesta es ese JSON y el nombre es de una
  herramienta declarada. Los saltos de línea y tabuladores literales dentro de cadenas se escapan; nunca se
  cierra ni trunca una cadena: si el JSON sigue roto, la respuesta se queda en `content` (el cliente puede
  pedir que se repita). En streaming las
  llamadas van en el fragmento en que se completan. Los turnos `assistant` con `tool_calls` y `role:"tool"`
  (con `tool_name`) se renderizan con la plantilla. Si la plantilla no admite tools: 400
  `"<modelo> does not support tools"`.
- **`format`**: `"json"` o un esquema JSON. Como Ollama, el esquema se convierte en una gramática propia
  (`src/json_grammar.cpp`, EBNF de xgrammar vía `StructuredOutputConfig::grammar`): las propiedades salen en el
  orden del esquema y los espacios entre elementos están acotados (`"" | " " | "\n" [ \t]{0,20}`). Con el modo
  `json_schema` de xgrammar los espacios eran libres y un modelo con muestreo podía quedarse emitiendo espacios
  hasta `num_predict`. Admite `type`, `properties`/`required`, `items`/`minItems`/`maxItems`, `enum`, `const`,
  `anyOf`/`oneOf`, `$ref` (`#/$defs`, `#/definitions`) y `minLength`/`maxLength`; lo demás se acepta como cualquier
  valor. En OpenAI, `response_format` (`json_object` / `json_schema`). Un `format` no válido (p. ej. `"xml"` o
  `minItems` > `maxItems`) da 400 antes de cargar el modelo, también con streaming.
- **`think`**: activa/desactiva el razonamiento en plantillas que lo admiten (`enable_thinking`, p. ej. Gemma 4);
  el razonamiento va en `message.thinking` (`reasoning_content` en OpenAI), no en `content`. En modelos sin
  razonamiento, `think:true` da 400 `"<modelo>" does not support thinking`.

- **Imágenes** (`images` en base64, PNG/JPEG/BMP/GIF): se decodifican con stb_image y se pasan a `VLMPipeline`
  en modelos multimodales. GenAI las asocia al último mensaje de usuario, así que se juntan las de toda la
  conversación. En modelos solo de texto: 400 `"<modelo> does not support images"`.

### Embeddings

Los IR de embeddings (sin la entrada `beam_idx` de los LLM de GenAI) se cargan con `TextEmbeddingPipeline` y
declaran `capabilities: ["embedding"]`. Ocupan un **hueco propio**: pueden estar cargados a la vez que el modelo
de chat (un RAG no obliga a recargar el LLM), con su propio `keep_alive`; `/api/ps` lista ambos. Pooling: último
token con relleno a la izquierda en modelos decoder (Qwen3-Embedding), CLS/media en encoders. Vectores
normalizados; entradas de hasta 8192 tokens (con `truncate:false`, 400 si no caben).

Con Qwen3-Embedding conviene que el **cliente** anteponga a las consultas (no a los documentos) la instrucción
del modelo: `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ...`.
El servidor no la añade (igual que Ollama). Medido por ov-client: sin ella, relacionadas 0.43–0.55 y no
relacionadas hasta 0.36; con ella, 0.44–0.63 frente a ≤0.27 (umbral razonable: ~0.40).

```sh
ov-serve pull qwen3-embedding:0.6b-int8   # -> OpenVINO/Qwen3-Embedding-0.6B-int8-ov
curl localhost:11434/api/embed -d '{"model":"qwen3-embedding:0.6b","input":["hola","adiós"]}'
```

## Modelos

### Dónde se guardan y qué formatos se leen

Se descubren automáticamente al arrancar y en cada petición, en la carpeta de modelos del usuario:
**`~/.ov-serve/models`** por defecto (como `~/.ollama/models`), o la de `OVS_MODELS` / `--models-dir`. No depende
del directorio desde el que se ejecute ov-serve, y cada usuario tiene la suya. Los scripts de descarga y conversión
guardan en la misma carpeta. Si los modelos están en otro disco, basta un enlace simbólico:
`ln -s /ruta/a/models ~/.ov-serve/models`.

1. **OpenVINO IR** — `<modelos>/<nombre>/openvino_model.xml` (+ tokenizer/detokenizer IR). Es el formato
   nativo y el más rápido. Se descargan ya convertidos con `ov-serve pull` (ver abajo) o se convierten con
   `scripts/convert.sh` (optimum-intel) los que no estén publicados.
2. **GGUF** — `<modelos>/<nombre>.gguf`.
3. **Almacén de Ollama** (solo con `--ollama`) — lee `~/.ollama/models/manifests` y carga directamente los blobs GGUF
   (ej. `qwen2.5-coder:7b`). Soporte experimental de GenAI: solo algunas arquitecturas
   (llama, qwen2, qwen3…) y cuantizaciones (Q4_0, Q4_1, Q4_K, Q8_0, F16).

Si el nombre existe en la carpeta de modelos y en Ollama, gana la carpeta de modelos. Se admite un nivel de namespace
(y `hf.co/<org>/<repo>`, lo que deja `ov-serve pull hf.co/...`):
`<modelos>/batiai/gemma4-e4b:q4/` se expone como `batiai/gemma4-e4b:q4`. Los GGUF vía OpenVINO rinden bastante
peor que los IR, por eso Ollama está desactivado por defecto.

### Descargar modelos (`ov-serve pull`)

La organización [OpenVINO en Hugging Face](https://huggingface.co/OpenVINO) publica unos 190 LLM ya convertidos
(Qwen3, Qwen3.5, Qwen3-Coder, Qwen3-VL, DeepSeek-R1-Distill, Phi-4, Gemma, Mistral…) en int4, int8 y fp16.
`pull` traduce un nombre de Ollama a uno de esos repos y lo descarga, sin necesidad de Ollama ni de Python:

```sh
ov-serve pull qwen3:8b                  # -> OpenVINO/Qwen3-8B-int4-ov   (int4 por defecto)
ov-serve pull qwen3:8b-int8             # otra cuantización (int4, int8, fp16, nf4; q4_K_M -> int4, q8_0 -> int8)
ov-serve pull qwen2.5-coder:7b          # -> Qwen2.5-Coder-7B-Instruct-int4-ov (la instruct, como en Ollama)
ov-serve pull deepseek-r1:7b            # -> DeepSeek-R1-Distill-Qwen-7B-int4-ov
ov-serve pull hf.co/OpenVINO/Phi-4-mini-instruct-int4-ov   # un repo concreto, de cualquier organización
ov-serve pull qwen3:8b --dry-run        # solo muestra el repo, los archivos y el destino

ov-serve rm qwen3:8b                    # borrarlo
```

- Elección del repo: la familia tiene que coincidir (`phi4-mini` = `Phi-4-mini`), el tamaño y las variantes del
  tag tienen que estar (`1.5b-base`, `30b`), la cuantización tiene que ser la pedida y gana el que menos añade
  (`qwen3:8b` es `Qwen3-8B`, no `Qwen3-VL-8B-Instruct`). Si la familia tiene varios tamaños y no se indica, error
  con la lista. Si no hay IR publicado, error con los repos de esa familia (o la sugerencia de `scripts/convert.sh`).
- La lista de repos se guarda un día en `~/.cache/ov-serve/openvino-repos.json`. Si el listado de Hugging Face
  falla, se usa la guardada y, sin ninguna, se prueban los nombres probables (`qwen3-8b-int4-ov`…).
- Descarga en `<modelos>/.partial/<nombre>` fijando el commit del repo, reanudable (si se corta, el siguiente
  `pull` continua), con SHA-256 de cada archivo grande (y SHA-1 de git de los pequeños), y se mueve a
  `<modelos>/<nombre>` al terminar: el servidor nunca ve un modelo a medias. Repetir el `pull` actualiza el modelo
  si el repo cambió (solo baja lo que cambió) o termina enseguida si está al día.
- No sobrescribe una carpeta que no haya creado `pull` (p. ej. un modelo convertido a mano): da error 409.
- Repos privados o con licencia que aceptar: `export HF_TOKEN=...` (el token solo se envía a huggingface.co).
- `scripts/pull_hf.sh <repo> <nombre>` sigue disponible y hace lo mismo con curl.

## Compilar e instalar

Pasos para pasar de un clon del repo a un `ov-serve` funcionando. El repo solo trae el código: OpenVINO GenAI, las
librerías de C++ y los modelos se descargan en los pasos 3, 4 y 6.

**1. Requisitos.** Linux x86_64 con glibc ≥ 2.28, un compilador C++20 reciente (desarrollado con GCC 16 y CMake 4.3),
CMake ≥ 3.20, git, curl, OpenSSL (para `pull`), el cargador de OpenCL (`libOpenCL.so.1`: OpenVINO GenAI enlaza con
él aunque solo se use la CPU; no hace falta GPU) y conexión a internet. Espacio: ~1 GB para el repo compilado más
lo que ocupen los modelos. Memoria: el modelo (un 7B en int4 ocupa ~4.5 GB) más la caché KV que reserva el
servidor al cargarlo (`--kv-cache`, 4 GB por defecto); con 8 GB de RAM usa un modelo pequeño y `--kv-cache 1`.

```sh
sudo apt install build-essential cmake git curl libssl-dev ocl-icd-libopencl1   # Debian / Ubuntu
sudo dnf install gcc-c++ make cmake git curl openssl-devel ocl-icd               # Fedora / RHEL
```

**2. Clonar el repo.**

```sh
git clone https://github.com/jcatanop/openvino-serve.git
cd openvino-serve
```

**3. Descargar OpenVINO GenAI** (el runtime de inferencia, ~140 MB, en `third_party/`, que git ignora):

```sh
scripts/fetch_openvino_genai.sh
```

Elige solo el paquete oficial que encaja con la glibc del sistema (Ubuntu 26/24/22/20 o RHEL 8) y comprueba su
SHA-256. Para forzar uno: `scripts/fetch_openvino_genai.sh 2026.4 ubuntu24`. No hace falta instalar OpenVINO en
el sistema ni ejecutar `setupvars.sh`.

**4. Compilar.** La primera configuración baja también cpp-httplib, nlohmann/json y stb_image (FetchContent):

```sh
cmake -S . -B build
cmake --build build -j
```

**5. Comprobar el binario:**

```sh
./build/ov-serve --version     # ov-serve 0.6.0 (commit abc1234)
./build/ov-serve --help        # la versión nueva lista --parallel y --kv-cache
```

La versión sigue siendo 0.6.0 hasta que se publique la siguiente: lo que distingue la versión nueva es el commit
(el mismo que `git log -1 --oneline`) y las opciones `--parallel` y `--kv-cache` en la ayuda.

**6. Descargar un modelo y arrancar.** Los modelos van a `~/.ov-serve/models`, fuera del repo:

```sh
./build/ov-serve pull qwen3:8b       # o uno más pequeño para probar: qwen3:1.7b
./build/ov-serve                     # servidor en 127.0.0.1:11434
curl localhost:11434/api/chat -d '{"model":"qwen3:8b","stream":false,"messages":[{"role":"user","content":"hola"}]}'
```

Para comprobar las peticiones simultáneas, lanza varias a la vez desde otra terminal: deberían tardar casi lo
mismo que una sola, y el log del servidor muestra `continuous batching x4` al cargar el modelo.

```sh
time (for i in 1 2 3 4; do
  curl -s localhost:11434/api/generate -o /dev/null \
    -d '{"model":"qwen3:8b","prompt":"Cuenta hasta 30","stream":false,"options":{"num_predict":64}}' &
done; wait)
```

**7. (Opcional) Instalar** para usar `ov-serve` desde cualquier carpeta, en vez de `./build/ov-serve` (ver abajo).

Problemas frecuentes:

- `No se encuentra OpenVINO GenAI en ...`: falta el paso 3 (o falló la descarga). Con el paquete en otro sitio:
  `cmake -S . -B build -DOV_GENAI_ROOT=/ruta/al/paquete`.
- `Could NOT find OpenSSL`: falta `libssl-dev` (`openssl-devel` en Fedora).
- `Falta libOpenCL.so.1` al configurar, o al enlazar `libOpenCL.so.1 ... not found` y `undefined reference to
  clCreateBuffer...`: falta `ocl-icd-libopencl1` (`ocl-icd` en Fedora). Instálalo y repite `scripts/install.sh`
  (o el paso 4). Si `install.sh` falla al compilar no instala nada: por eso después no se encuentra `ov-serve`.
- Errores de `GLIBC_2.xx not found` al arrancar: el paquete de OpenVINO es para un sistema más nuevo. Borra
  `third_party/openvino_genai*` y repite el paso 3 indicando otro paquete (p. ej. `ubuntu22`).
- Puerto 11434 ocupado (por ejemplo, por Ollama): `./build/ov-serve --port 11500`.

### Instalar

`scripts/install.sh` compila en Release e instala el binario con el runtime de OpenVINO que usa (≈150 MB, sin los
frontends de ONNX/TF/PyTorch), para ejecutar `ov-serve` desde cualquier carpeta sin depender del repo:

```sh
scripts/install.sh                       # ~/.local/bin/ov-serve + ~/.local/lib/ov-serve/  (solo tu usuario)
scripts/install.sh --prefix /usr/local    # todos los usuarios (sudo solo para copiar)
scripts/install.sh --pull                # git pull --ff-only y reinstalar: la última versión de la rama
scripts/install.sh --npu                 # incluir el plugin NPU (~160 MB más)
scripts/install.sh --uninstall [--prefix /usr/local]
```

Reinstalar es actualizar: se borra la versión anterior (binario y librerías) y se muestra la versión de antes y la
de ahora. Un `ov-serve` en marcha sigue con la versión vieja hasta reiniciarlo. Los modelos no se tocan.
El binario instalado busca sus librerías en `<prefijo>/lib/ov-serve` (RPATH `$ORIGIN/../lib/ov-serve`).

### Actualizar una instalación existente

En una máquina que ya tiene un clon y un `ov-serve` instalado (p. ej. la v0.6.0 de `main`):

```sh
cd openvino-serve
git checkout main
git pull --ff-only                   # en adelante, este paso y el último equivalen a scripts/install.sh --pull
scripts/fetch_openvino_genai.sh      # no descarga nada si el paquete que corresponde ya está en third_party/
scripts/install.sh                   # recompila e instala; muestra la versión de antes y la de ahora
```

- Reinicia el servidor: uno que ya estaba en marcha sigue con la versión vieja.
- Los modelos de `~/.ov-serve/models` valen tal cual; no hay que volver a descargarlos.
- Si el clon se compiló con otro paquete de OpenVINO (por ejemplo, el de Ubuntu 26 en un sistema con glibc más
  antigua) o CMake se queja de la caché de `build/`, borra `build/` y repite `scripts/install.sh`.
- Novedades que cambian el uso de memoria: al cargar un modelo IR el servidor reserva la caché KV
  (`--kv-cache`, 4 GB) y atiende hasta 4 peticiones a la vez (`--parallel`). Con poca RAM, baja la caché con
  `--kv-cache 1` (ver «Peticiones simultáneas»). El resto de cambios está en `CHANGELOG.md`.

### Versionado

- La versión vive solo en `project(openvino_serve VERSION x.y.z)` de `CMakeLists.txt`; cada build genera
  `build/generated/version.hpp` con esa versión y el commit de git (sufijo `-dirty` si hay cambios sin commit).
- La muestran el banner de arranque, `--version` y `GET /api/version`.
- Cada versión tiene su tag de git (`v0.1.0`) y su entrada en `CHANGELOG.md`.

El binario de `build/` lleva RPATH al paquete de `third_party/`, no hace falta `setupvars.sh`.

## Arquitectura

```
src/main.cpp            opciones y subcomandos, arranque del servidor HTTP (cpp-httplib, thread pool)
src/cli.cpp             ov-serve list / rm
src/api.cpp             rutas /api/* (Ollama, NDJSON) y /v1/* (OpenAI, SSE)
src/engine.cpp          ContinuousBatchingPipeline (IR) / LLMPipeline (GGUF) + TextEmbeddingPipeline: carga, keep_alive,
                        mapeo de opciones -> GenerationConfig, streaming por callback, métricas
src/model_registry.cpp  descubrimiento de modelos (IR, GGUF, almacén de Ollama) y lectura de la plantilla
src/output_parser.cpp   separa en streaming contenido, razonamiento y llamadas a herramientas
src/json_grammar.cpp    esquema JSON -> gramática EBNF para format
src/image.cpp           base64 -> imagen RGB (stb_image) -> ov::Tensor para VLMPipeline
src/pull.cpp            pull: nombre -> repo de Hugging Face, cliente HTTPS (OpenSSL), descarga verificada
```

- Modelos IR: `ContinuousBatchingPipeline` con un hilo propio que llama a `step()`; cada petición se encola, ese
  hilo la añade entre dos pasos y la petición lee sus tokens de su `GenerationHandle` (ver «Peticiones
  simultáneas»). GGUF: `LLMPipeline`, de una en una.
- La plantilla de chat la aplica GenAI (Jinja del `tokenizer_config.json` o del GGUF), no los templates Go de Ollama.
- Las métricas (`prompt_eval_count`, `eval_duration`, ...) salen de `PerfMetrics` de GenAI.

## GPU Intel (Iris Xe)

OpenVINO trae el plugin GPU, pero necesita el runtime de cómputo de Intel y permisos sobre `/dev/dri/renderD128`:

```sh
sudo apt install intel-opencl-icd libze-intel-gpu1   # runtime OpenCL / Level Zero de Intel
sudo usermod -aG render $USER                          # cerrar sesión y volver a entrar
python3 -c "import openvino as ov; print(ov.Core().available_devices)"   # debe listar ['CPU', 'GPU']
```

La primera carga de un modelo en GPU compila los kernels (~78 s para 7B); queda en `~/.cache/ov-serve` y las
siguientes cargas tardan segundos. El i7-1165G7 (Tiger Lake) no tiene NPU.

## Resultados (i7-1165G7 + Iris Xe, enchufado, perfil performance, 2026-09-30)

Medido con `scripts/bench.sh <host> <modelo> 3`: 100 tokens máx., temperatura 0, y un id aleatorio al inicio
de cada prompt para que ningún servidor reutilice caché de prefijo. Valores en caliente (media de 3).

**Qwen2.5 7B, int4**

| Servidor / dispositivo | Formato | Generación | Prompt corto (~50 tok) | Prompt largo (~1130 tok) |
|---|---|---|---|---|
| Ollama 0.32.5 / CPU | GGUF Q4_K_M | 5.7 tok/s | 58 tok/s | 31 tok/s |
| ov-serve / CPU | OpenVINO IR int4 | 5.7 tok/s | 63 tok/s | **58 tok/s** |
| ov-serve / GPU Iris Xe | OpenVINO IR int4 | 2.8 tok/s | 56 tok/s | **144 tok/s** |
| ov-serve / CPU | mismo GGUF de Ollama | 3.5 tok/s* | — | — |

**Qwen2.5 1.5B, int4** (en Ollama: `qwen2.5-coder:1.5b-base`, misma arquitectura y tamaño)

| Servidor / dispositivo | Generación | Prompt corto | Prompt largo |
|---|---|---|---|
| Ollama / CPU | 22.9 tok/s | 170 tok/s | 143 tok/s |
| ov-serve / CPU | **25.1 tok/s** | 284 tok/s | 269 tok/s |
| ov-serve / GPU Iris Xe | 13.6 tok/s | 294 tok/s | **549 tok/s** |

\* medición anterior, con otro método. Una versión previa de este README reportaba 189 tok/s de prompt para
ov-serve/CPU: estaba inflada porque GenAI reutilizaba KV-cache entre peticiones con el mismo prompt.

Conclusiones:
- **Generación de tokens:** en CPU, ov-serve empata con Ollama en 7B y le gana ~10 % en 1.5B. La **iGPU es
  ~2× más lenta** que la CPU: generar está limitado por el ancho de banda de memoria (compartida) y la CPU,
  con AVX-512 VNNI, lo aprovecha mejor que la Xe-LP.
- **Procesamiento de prompt:** es donde OpenVINO gana claramente, sobre todo con prompts largos. En 7B con
  ~1100 tokens: Ollama 31 tok/s → ov-serve CPU 58 → ov-serve GPU 144 (**4.7×**). Esto importa para RAG,
  asistentes de código con mucho contexto y conversaciones largas.
- No hay un dispositivo mejor para todo: la GPU procesa el prompt más rápido, la CPU genera más rápido.
  OpenVINO permite `HETERO`/pipelines separados, a explorar.
- Ollama detecta la Iris Xe (Vulkan) pero la descarta por defecto (`OLLAMA_IGPU_ENABLE=1` para activarla);
  no está medido aquí.
- Cargar GGUF de Ollama en OpenVINO funciona pero es lento (conversión de ~44 s, generación 3.5 tok/s).
  Para reemplazar Ollama hay que usar modelos IR.
- La primera inferencia tras cargar es lenta (compilación): conviene un warm-up al cargar.

## Equivalencias de los modelos de Ollama

Los modelos IR se guardan en `~/.ov-serve/models` con **el mismo nombre que en Ollama**, así un cliente puede comparar ambos
servidores cambiando solo el puerto. Descarga: `ov-serve pull <nombre>` o `scripts/pull_hf.sh <repo> <nombre>`.

| Ollama | Equivalente OpenVINO IR | Estado |
|---|---|---|
| `qwen2.5-coder:7b` | `OpenVINO/Qwen2.5-Coder-7B-Instruct-int4-ov` (oficial) | ✅ |
| `qwen2.5-coder:14b` | `OpenVINO/Qwen2.5-Coder-14B-Instruct-int4-ov` (oficial, 8.5 GB) | ✅ |
| `batiai/gemma4-e4b:q4` | `OpenVINO/gemma-4-E4B-it-int4-ov` (oficial, 6.5 GB, multimodal → VLMPipeline, texto e imágenes) | ✅ |
| `qwen2.5-coder:1.5b-base` | no hay oficial del *base*; generado con `scripts/convert.sh Qwen/Qwen2.5-Coder-1.5B` | ✅ |
| `llama3.1:8b` | sin IR oficial (hay conversiones de terceros, p. ej. `EmbeddedLLM/Llama-3.1-8B-Instruct-int4-sym-ov`) | ❌ |
| `gemma4:12b` | sin IR oficial; convertir necesita >24 GB de RAM | ❌ |
| `ornith:9b` | sin IR; convertir `ornith-ai/Ornith-1.0-9B` necesita >19 GB de RAM | ❌ |
| `qwen3-embedding:0.6b` | `OpenVINO/Qwen3-Embedding-0.6B-int8-ov` (oficial, 640 MB, multilingüe, 1024 dim.) | ✅ |
| `nomic-embed-text` | sin IR oficial; usar `qwen3-embedding:0.6b` (multilingüe) | ❌ |

Conversión propia (`scripts/convert.sh`, optimum-intel, límite de 19 GB sin swap): 1.5B OK (pico 8.6 GB);
7B falló al alcanzar 19 GB aun cargando en bf16. Desde 7B en adelante hace falta swap o usar IR ya publicados.
