#!/usr/bin/env bash
# Smart PDF Assistant - lancement local sur Ubuntu (sans Docker) : ./run.sh
#   PORT=8080 ./run.sh        autre port
#   HOST=0.0.0.0 ./run.sh     accessible depuis le réseau local
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

info() { printf '\033[1;34m[smart-pdf]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[erreur]\033[0m %s\n' "$*" >&2; exit 1; }

# --- 0) Configuration --------------------------------------------------------
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-${APP_PORT:-8000}}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
LLM_MODEL="${LLM_MODEL:-llama3.1}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"

download() {  # download URL -> stdout (curl ou wget)
  if command -v curl >/dev/null 2>&1; then curl -LsSf "$1"
  elif command -v wget >/dev/null 2>&1; then wget -qO- "$1"
  else fail "Installez curl : sudo apt install -y curl"; fi
}

# --- 1) uv + Python 3.12 (indépendant de la version Python d'Ubuntu) -----------
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  info "Installation de uv (gestionnaire Python)..."
  { download https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; } || true
  if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user --quiet uv 2>/dev/null \
      || python3 -m pip install --user --quiet --break-system-packages uv 2>/dev/null || true
  fi
  command -v uv >/dev/null 2>&1 \
    || fail "Installation de uv impossible. Essayez : sudo apt install -y curl && curl -LsSf https://astral.sh/uv/install.sh | sh"
fi

if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
  info "Création de l'environnement Python 3.12 (.venv)..."
  rm -rf .venv
  uv venv --python 3.12 .venv >/dev/null
fi

if [ ! -f .venv/.installed ] || [ requirements.lock -nt .venv/.installed ]; then
  info "Installation des dépendances (première fois : quelques minutes)..."
  uv pip install --python .venv/bin/python -r requirements.lock
  touch .venv/.installed
fi
.venv/bin/python -c "import chainlit, langchain_ollama, langchain_chroma, pypdf" \
  || fail "Dépendances incomplètes. Supprimez .venv puis relancez ./run.sh"

# --- 2) Ollama ----------------------------------------------------------------
ollama_models() {  # liste des modèles installés, vide si Ollama ne répond pas
  .venv/bin/python - "$OLLAMA_BASE_URL" <<'PY' 2>/dev/null
import json, sys, urllib.request
with urllib.request.urlopen(sys.argv[1].rstrip("/") + "/api/tags", timeout=3) as r:
    for m in json.load(r).get("models", []):
        print(m["name"])
PY
}

if ! ollama_models >/dev/null; then
  command -v ollama >/dev/null 2>&1 || fail "Ollama n'est pas installé : curl -fsSL https://ollama.com/install.sh | sh"
  info "Démarrage d'Ollama..."
  (nohup ollama serve >/tmp/ollama-smart-pdf.log 2>&1 &)
  for _ in $(seq 1 30); do ollama_models >/dev/null && break; sleep 1; done
  ollama_models >/dev/null || fail "Ollama ne répond pas sur $OLLAMA_BASE_URL (voir /tmp/ollama-smart-pdf.log)"
fi

installed="$(ollama_models)"
for m in "$LLM_MODEL" "$EMBED_MODEL"; do
  if ! grep -qE "^${m}(:latest)?$" <<<"$installed"; then
    command -v ollama >/dev/null 2>&1 || fail "Modèle $m absent et commande ollama introuvable."
    info "Téléchargement du modèle $m..."
    OLLAMA_HOST="$OLLAMA_BASE_URL" ollama pull "$m"
  fi
done

# --- 3) Port libre ------------------------------------------------------------
port_busy() { .venv/bin/python -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', $1)) != 0)"; }
start_port="$PORT"
while port_busy "$PORT"; do
  PORT=$((PORT + 1))
  [ "$PORT" -gt $((start_port + 20)) ] && fail "Aucun port libre entre $start_port et $PORT."
done
[ "$PORT" != "$start_port" ] && info "Port $start_port occupé, utilisation du port $PORT."

# --- 4) Lancement ---------------------------------------------------------------
user_hint="$(printf '%s' "${APP_USERS:-admin:admin}" | cut -d, -f1)"
info "Application : http://localhost:$PORT"
info "Connexion   : ${user_hint%%:*} / ${user_hint#*:}   (modifiable dans .env, APP_USERS)"
info "Arrêt       : Ctrl+C"
exec .venv/bin/chainlit run app.py --host "$HOST" --port "$PORT" --headless
