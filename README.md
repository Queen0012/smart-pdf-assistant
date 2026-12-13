# 📄 Smart PDF Assistant

Assistant **RAG 100 % local** pour discuter avec vos PDF — interface Chainlit, modèles Ollama, base vectorielle Chroma, historique SQLite.

![Chainlit](https://img.shields.io/badge/Chainlit-2.12-orange) ![Ollama](https://img.shields.io/badge/Ollama-llama3.1-black) ![Chroma](https://img.shields.io/badge/Chroma-1.5-blue) ![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)

![Accueil](docs/screenshots/accueil.png)

| Profils | Réglages | Sources citées |
|---|---|---|
| ![Profils](docs/screenshots/profils.png) | ![Réglages](docs/screenshots/reglages.png) | ![Sources](docs/screenshots/sources.png) |

## Fonctionnalités

| Interface | Détail |
|---|---|
| 🔐 Connexion | Comptes définis dans `.env` (`APP_USERS`) |
| 🗂️ Historique (barre latérale) | Conversations sauvegardées (SQLite) ; à la reprise, le PDF indexé et la mémoire sont restaurés |
| ▾ Profils | *Smart PDF Assistant* (précis), *Mode pédagogue*, *Mode analyste* |
| 💡 Suggestions | Résumer, Points clés, Quiz, Expliquer — demandent le PDF s'il manque |
| 📎 Pièces jointes | Un ou plusieurs PDF par conversation (200 Mo max) |
| 🧰 Outils (commandes) | `Résumé`, `Points-clés`, `Quiz`, `Expliquer` |
| ⚙️ Réglages | Modèle Ollama installé, température, nombre d'extraits *k*, taille des extraits, sources on/off |
| 🎙️ Micro | Question à la voix, transcription locale (faster-whisper) |
| 📚 Sources | Citations `[n]` + extraits cliquables avec fichier et page |
| 🌗 Thème, Lisez-moi | Clair/sombre, page `chainlit.md` |

Pipeline RAG : extraction page par page (pypdf) → découpage récursif → embeddings `nomic-embed-text` (avec préfixes de tâche) → Chroma persisté **par conversation** → reformulation de la question de suivi → recherche **MMR** → réponse en streaming de `llama3.1` avec citations.

---

## Option A — Docker (recommandé, tout est inclus)

Prérequis : Docker Engine + plugin Compose (`sudo apt install docker.io docker-compose-v2`).

```bash
cd smart-pdf-assistant
./docker-start.sh                 # crée .env puis lance : ollama + téléchargement des modèles + app
docker compose logs -f ollama-init app   # suivre le 1er téléchargement (~5 Go)
```

Ouvrez **http://localhost:8000** — identifiants par défaut `admin` / `admin` (à changer dans `.env`).

Arrêt : `docker compose down` · Données conservées dans les volumes `ollama` et `app-data`.

**GPU NVIDIA** : installez le *NVIDIA Container Toolkit* puis décommentez le bloc `deploy` du service `ollama` dans `docker-compose.yml`.

> Si Ollama tourne déjà sur votre machine, ce n'est pas gênant : le conteneur Ollama n'expose pas de port sur l'hôte.

## Option B — Ubuntu natif (sans Docker)

```bash
curl -fsSL https://ollama.com/install.sh | sh     # si Ollama n'est pas installé
sudo apt install -y python3-venv                  # si besoin
cd smart-pdf-assistant
./run.sh
```

`run.sh` crée `.venv`, installe les dépendances, démarre Ollama si nécessaire, télécharge `llama3.1` et `nomic-embed-text` s'ils manquent, puis lance l'app sur **http://localhost:8000** (`PORT=8080 ./run.sh` pour un autre port).

Manuellement :

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.1 && ollama pull nomic-embed-text
chainlit run app.py
```

## Configuration (`.env`)

| Variable | Défaut | Rôle |
|---|---|---|
| `APP_USERS` | `admin:admin` | Comptes `user:mdp,user2:mdp2` |
| `LLM_MODEL` | `llama3.1` | Modèle de chat par défaut (changeable dans ⚙️) |
| `EMBED_MODEL` | `nomic-embed-text` | Modèle d'embeddings |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | URL d'Ollama |
| `LLM_NUM_CTX` | `8192` | Fenêtre de contexte envoyée à Ollama |
| `RETRIEVER_TOP_K` | `5` | Extraits récupérés par question |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Découpage des PDF |
| `WHISPER_MODEL` | `small` | Modèle de transcription du micro |

> ⚠️ Si vous changez `EMBED_MODEL`, les PDF déjà indexés devront être rechargés dans une nouvelle conversation.

## Structure

```
smart-pdf-assistant/
├── app.py                 # Interface Chainlit : auth, profils, suggestions, réglages, commandes, audio
├── spa/
│   ├── config.py          # Variables d'environnement
│   ├── rag.py             # Extraction PDF, index Chroma par conversation, prompts
│   ├── persistence.py     # Historique SQLite + stockage local des sources
│   └── audio.py           # Transcription faster-whisper
├── public/                # Avatar, logos, favicon, icônes, CSS, image de connexion
├── .chainlit/config.toml  # UI : nom, langue fr-FR, upload PDF, audio, thème…
├── chainlit.md            # Page « Lisez-moi »
├── Dockerfile · docker-compose.yml · docker-start.sh
├── run.sh                 # Lancement natif Ubuntu
└── data/                  # (créé au lancement) chainlit.db, chroma/, uploads/, files/
```

## Dépannage

- **« Impossible de joindre Ollama »** : `curl http://localhost:11434/api/tags` doit répondre ; en Docker : `docker compose ps`.
- **« Modèle introuvable »** : `ollama pull llama3.1` et `ollama pull nomic-embed-text` (ou `docker compose run --rm ollama-init`).
- **PDF scanné → « pas de texte extractible »** : passez-le dans un OCR : `sudo apt install ocrmypdf && ocrmypdf in.pdf out.pdf`.
- **Réponses lentes sur CPU** : choisissez un modèle plus léger dans ⚙️ (ex. `ollama pull llama3.2:3b`).
- **Micro** : le modèle Whisper est téléchargé au premier usage (connexion Internet requise une fois).
- **Réinitialiser toutes les données** : supprimez `data/` (natif) ou `docker compose down -v` (Docker).
