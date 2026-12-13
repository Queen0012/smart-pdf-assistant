#!/usr/bin/env bash
# Lancement avec Docker : ./docker-start.sh   (arrêt : docker compose down)
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env
docker compose up -d --build
echo
echo "Premier lancement : téléchargement des modèles (plusieurs minutes). Suivi :"
echo "  docker compose logs -f ollama-init app"
echo "Application : http://localhost:$(grep -E '^APP_PORT=' .env | cut -d= -f2 || echo 8000)"
