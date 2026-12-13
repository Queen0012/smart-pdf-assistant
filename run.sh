#!/usr/bin/env bash
# Lancement natif sur Ubuntu (sans Docker) : ./run.sh
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
LLM_MODEL="${LLM_MODEL:-llama3.1}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"

say() { printf '\033[1;33m▶ %s\033[0m\n' "$*"; }

# 1) Python + venv
PY="$(command -v python3.12 || command -v python3)"
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python >= 3.10 requis." >&2; exit 1
fi
if [ ! -d .venv ]; then
  say "Création de l'environnement virtuel (.venv)"
  "$PY" -m venv .venv || { echo "Installez le module venv : sudo apt install python3-venv" >&2; exit 1; }
fi
. .venv/bin/activate
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
  say "Installation des dépendances Python"
  pip install --upgrade pip >/dev/null
  pip install -r requirements.txt
  touch .venv/.installed
fi

# 2) Ollama
if ! curl -fs "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; then
  if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama n'est pas installé. Installez-le avec :" >&2
    echo "  curl -fsSL https://ollama.com/install.sh | sh" >&2
    exit 1
  fi
  say "Démarrage d'Ollama"
  (ollama serve >/tmp/ollama.log 2>&1 &)
  for _ in $(seq 1 30); do curl -fs "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1 && break; sleep 1; done
fi
for m in "$LLM_MODEL" "$EMBED_MODEL"; do
  if ! curl -fs "$OLLAMA_BASE_URL/api/tags" | grep -q "\"name\":\"$m"; then
    say "Téléchargement du modèle $m"
    OLLAMA_HOST="$OLLAMA_BASE_URL" ollama pull "$m"
  fi
done

# 3) Application
say "Smart PDF Assistant → http://localhost:$PORT"
exec chainlit run app.py --host 0.0.0.0 --port "$PORT" --headless
