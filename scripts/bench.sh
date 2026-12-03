#!/usr/bin/env bash
# Mide velocidad de un modelo en cualquier servidor con API de Ollama (ov-serve u Ollama).
# Uso: scripts/bench.sh <host:puerto> <modelo> [repeticiones]
# Hace una carga en frio y luego N repeticiones con prompt corto y con prompt largo (~1000 tokens).
set -euo pipefail

host="${1:?uso: $0 <host:puerto> <modelo> [repeticiones]}"
model="${2:?falta modelo}"
runs="${3:-3}"

short="Explain what a mutex is in two sentences."
long="Summarize the following text in one sentence. $(for i in $(seq 1 60); do printf 'Operating systems use locks, semaphores and condition variables to coordinate threads that share memory. '; done)"

run() {  # $1 etiqueta, $2 prompt
    # id aleatorio al inicio: evita que Ollama reutilice su cache de prefijo entre repeticiones
    local body nonce="[req $RANDOM$RANDOM] "
    body=$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[1],"prompt":sys.argv[2],"stream":False,
        "options":{"num_predict":100,"temperature":0}}))' "$model" "$nonce$2")
    curl -s "http://$host/api/generate" -d "$body" | python3 -c '
import json,sys
d=json.load(sys.stdin)
if "error" in d: sys.exit("error: "+d["error"])
g=d["eval_count"]/d["eval_duration"]*1e9 if d["eval_duration"] else 0
p=d["prompt_eval_count"]/d["prompt_eval_duration"]*1e9 if d["prompt_eval_duration"] else 0
pc,ec=d["prompt_eval_count"],d["eval_count"]
ld,td=d["load_duration"]/1e9,d["total_duration"]/1e9
print(f"{sys.argv[1]:<7} prompt {pc:>5} tok @ {p:7.1f} tok/s | gen {ec:>4} tok @ {g:5.1f} tok/s | load {ld:5.1f}s | total {td:5.1f}s")' "$1"
}

# Descargar para medir la carga en frio
curl -s "http://$host/api/generate" -d "{\"model\":\"$model\",\"keep_alive\":0}" >/dev/null
echo "== $model @ $host"
run frio "$short"
for i in $(seq 1 "$runs"); do run corto "$short"; done
for i in $(seq 1 "$runs"); do run largo "$long"; done
