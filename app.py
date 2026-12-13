"""Smart PDF Assistant - assistant RAG local pour discuter avec vos PDF.

Stack : Chainlit (UI) · LangChain · Ollama (LLM + embeddings) · Chroma (vecteurs) · SQLite (historique).
Lancement : ./run.sh   (ou : chainlit run app.py)
"""

from __future__ import annotations

import hmac
import os
import secrets
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import chainlit as cl
from chainlit.config import config as cl_config
from chainlit.input_widget import Select, Slider, Switch
from chainlit.types import ThreadDict
from langchain_core.documents import Document

from spa import audio
from spa.config import settings
from spa.persistence import LocalStorageClient, SQLiteDataLayer, element_owner, init_sqlite
from spa.rag import (
    COMMANDS,
    CONDENSE_PROMPT,
    PROFILE_STYLES,
    ThreadIndex,
    build_messages,
    cited_indices,
    delete_thread_data,
    get_llm,
    history_to_text,
    list_ollama_models,
)

DEFAULT_PROFILE = "Smart PDF Assistant"
ASK_PDF_TEXT = "Veuillez charger un fichier PDF pour commencer."

# ---------------------------------------------------------------------------
# Initialisation : dossiers, secret d'authentification, base SQLite
# ---------------------------------------------------------------------------
for d in (settings.data_dir, settings.chroma_dir, settings.files_dir, settings.uploads_dir):
    d.mkdir(parents=True, exist_ok=True)

if not os.getenv("CHAINLIT_AUTH_SECRET"):
    secret_file = settings.data_dir / ".auth_secret"
    if not secret_file.exists():
        secret_file.write_text(secrets.token_urlsafe(48))
        secret_file.chmod(0o600)
    os.environ["CHAINLIT_AUTH_SECRET"] = secret_file.read_text().strip()

init_sqlite(settings.db_path)
storage = LocalStorageClient(settings.files_dir, url_prefix="/files")


class AppDataLayer(SQLiteDataLayer):
    async def delete_thread(self, thread_id: str):
        await super().delete_thread(thread_id)
        delete_thread_data(thread_id)  # supprime aussi l'index Chroma et les PDF


@cl.data_layer
def get_data_layer():
    return AppDataLayer(
        conninfo=f"sqlite+aiosqlite:///{settings.db_path}",
        storage_provider=storage,
    )


# Route qui sert les fichiers persistés (sources, PDF) - réservée à leur propriétaire.
from chainlit.auth import get_current_user  # noqa: E402
from chainlit.server import app as fastapi_app  # noqa: E402
from fastapi import Depends, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402


@fastapi_app.get("/files/{object_key:path}", include_in_schema=False)
async def serve_file(object_key: str, current_user=Depends(get_current_user)):
    user_id = getattr(current_user, "id", None)
    if not user_id:
        raise HTTPException(status_code=404)
    if not object_key.startswith(f"{user_id}/"):
        # Éléments créés avant que le fil ne soit rattaché à l'utilisateur ("unknown/...")
        owner = await cl.make_async(element_owner)(settings.db_path, object_key)
        if owner != user_id:
            raise HTTPException(status_code=404)
    try:
        path = storage.path_for(object_key)
    except ValueError:
        raise HTTPException(status_code=404)
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)


# Placer la route avant le "catch-all" du frontend Chainlit.
fastapi_app.router.routes.insert(0, fastapi_app.router.routes.pop())


# ---------------------------------------------------------------------------
# Authentification et profils
# ---------------------------------------------------------------------------
@cl.password_auth_callback
def auth_callback(username: str, password: str) -> Optional[cl.User]:
    expected = settings.users.get(username)
    if expected and hmac.compare_digest(expected.encode(), password.encode()):
        role = "admin" if username == "admin" else "user"
        return cl.User(identifier=username, metadata={"role": role, "provider": "credentials"})
    return None


@cl.set_chat_profiles
async def chat_profiles(current_user: cl.User | None = None, language: str | None = None):
    icon = "/public/avatars/smart_pdf_assistant.png"
    return [
        cl.ChatProfile(
            name=DEFAULT_PROFILE,
            markdown_description="Réponses **précises et sourcées** à partir de vos PDF.",
            icon=icon,
            default=True,
        ),
        cl.ChatProfile(
            name="Mode pédagogue",
            markdown_description="Explications **simples**, exemples et analogies, idéal pour réviser.",
            icon=icon,
        ),
        cl.ChatProfile(
            name="Mode analyste",
            markdown_description="Réponses **structurées**, tableaux comparatifs, chiffres et limites.",
            icon=icon,
        ),
    ]


# ---------------------------------------------------------------------------
# Réglages et commandes
# ---------------------------------------------------------------------------
def current_settings() -> Dict:
    s = cl.user_session.get("chat_settings") or {}
    return {
        "model": s.get("model") or settings.llm_model,
        "temperature": float(s.get("temperature", settings.temperature)),
        "top_k": int(s.get("top_k", settings.top_k)),
        "chunk_size": int(s.get("chunk_size", settings.chunk_size)),
        "show_sources": bool(s.get("show_sources", True)),
    }


async def setup_ui() -> None:
    s = current_settings()
    models = await list_ollama_models()
    if s["model"] not in models and f"{s['model']}:latest" in models:
        s["model"] = f"{s['model']}:latest"
    if s["model"] not in models:
        models = [s["model"], *models]
    await cl.ChatSettings(
        [
            Select(id="model", label="Modèle LLM (Ollama)", values=models, initial_value=s["model"],
                   description="Modèles installés localement dans Ollama."),
            Slider(id="temperature", label="Température", initial=s["temperature"],
                   min=0, max=1, step=0.1, description="0 = factuel, 1 = créatif."),
            Slider(id="top_k", label="Extraits récupérés (k)", initial=s["top_k"], min=2, max=12, step=1),
            Slider(id="chunk_size", label="Taille des extraits à l'indexation", initial=s["chunk_size"],
                   min=400, max=2000, step=100,
                   description="S'applique aux prochains PDF chargés."),
            Switch(id="show_sources", label="Afficher les sources", initial=s["show_sources"]),
        ]
    ).send()
    await cl.context.emitter.set_commands(
        [
            {"id": name, "icon": c["icon"], "description": c["description"], "button": False, "persistent": False}
            for name, c in COMMANDS.items()
        ]
    )


@cl.on_settings_update
async def on_settings_update(new_settings: Dict):
    cl.user_session.set("chat_settings", new_settings)


# ---------------------------------------------------------------------------
# Index par conversation
# ---------------------------------------------------------------------------
def thread_id() -> str:
    return cl.context.session.thread_id


def get_index(create: bool = False) -> Optional[ThreadIndex]:
    index: Optional[ThreadIndex] = cl.user_session.get("index")
    if index is None and (create or (settings.chroma_dir / thread_id()).exists()):
        index = ThreadIndex(thread_id())
        cl.user_session.set("index", index)
    return index


def has_documents() -> bool:
    index = get_index()
    return index is not None and not index.is_empty()


def error_text(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "connect" in low or "connection refused" in low or "name or service not known" in low:
        return (
            f"Impossible de joindre Ollama sur `{settings.ollama_base_url}`. "
            "Vérifiez qu'il est démarré (`ollama serve` ou `docker compose ps`)."
        )
    if "not found" in low and ("model" in low or "pull" in low):
        return (
            f"Modèle introuvable dans Ollama : {msg}. "
            f"Installez-le avec `ollama pull {settings.llm_model}` et `ollama pull {settings.embed_model}`."
        )
    return f"Erreur : {msg}"


# ---------------------------------------------------------------------------
# Chargement et indexation des PDF
# ---------------------------------------------------------------------------
def is_pdf(element) -> bool:
    mime = (getattr(element, "mime", "") or "").lower()
    name = (getattr(element, "name", "") or "").lower()
    return bool(getattr(element, "path", None)) and (mime == "application/pdf" or name.endswith(".pdf"))


async def index_files(files: Sequence) -> int:
    """Indexe des PDF (pièces jointes ou réponses AskFileMessage). Retourne le nombre indexé."""
    index = get_index(create=True)
    chunk_size = current_settings()["chunk_size"]
    upload_dir = settings.uploads_dir / thread_id()
    upload_dir.mkdir(parents=True, exist_ok=True)
    indexed = 0
    for f in files:
        name = Path(f.name).name
        saved = upload_dir / name
        shutil.copyfile(f.path, saved)

        msg = cl.Message(content=f"Traitement de `{name}`...")
        await msg.send()
        try:
            report = await cl.make_async(index.add_pdf)(saved, name, chunk_size, settings.chunk_overlap)
        except Exception as exc:
            msg.content = f"Traitement de `{name}` impossible. {error_text(exc)}"
            await msg.update()
            continue

        if report.chunks == 0:
            msg.content = (
                f"`{name}` ne contient pas de texte extractible (PDF scanné ou image). "
                "Passez-le d'abord dans un OCR, par exemple `ocrmypdf entree.pdf sortie.pdf`, puis rechargez-le."
            )
            await msg.update()
            continue

        indexed += 1
        note = ""
        if report.empty_pages:
            note = f" {report.empty_pages} page(s) sans texte ont été ignorées."
        msg.content = (
            f"Traitement de `{name}` terminé : {report.pages} pages, {report.chunks} extraits.{note}\n\n"
            "Vous pouvez maintenant poser vos questions. Le menu Outils propose aussi : "
            "Résumé, Points-clés, Quiz, Expliquer."
        )
        await msg.update()
    return indexed


async def ask_for_pdf(content: str = ASK_PDF_TEXT) -> bool:
    """Demande un PDF jusqu'à ce qu'au moins un fichier soit indexé."""
    while True:
        files = await cl.AskFileMessage(
            content=content,
            accept=["application/pdf"],
            max_size_mb=200,
            max_files=5,
            timeout=3600,
        ).send()
        if not files:
            return False  # délai dépassé : l'utilisateur pourra joindre un PDF plus tard
        if await index_files(files) > 0:
            return True
        content = "Aucun PDF exploitable. Veuillez charger un autre fichier PDF."


# ---------------------------------------------------------------------------
# Cycle de vie de la conversation
# ---------------------------------------------------------------------------
@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("history", [])
    cl.user_session.set("index", None)
    await setup_ui()
    # Une conversation commence toujours par le chargement d'un PDF.
    await ask_for_pdf()


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    history: List[dict] = []
    for step in thread.get("steps", []):
        content = (step.get("output") or "").strip()
        meta = step.get("metadata") or {}
        if not content:
            continue
        if step.get("type") == "user_message":
            history.append({"role": "user", "content": content})
        elif step.get("type") == "assistant_message" and isinstance(meta, dict) and meta.get("rag_answer"):
            history.append({"role": "assistant", "content": content.split("\n\n**Sources :**")[0]})
    cl.user_session.set("history", history[-settings.history_turns * 2:])
    cl.user_session.set("index", None)
    await setup_ui()
    if not has_documents():
        await ask_for_pdf("Le PDF de cette conversation est introuvable. Veuillez le charger à nouveau.")


# ---------------------------------------------------------------------------
# Questions / réponses
# ---------------------------------------------------------------------------
async def condense_question(question: str, history: List[dict], model: str) -> str:
    if not history:
        return question
    llm = get_llm(model, temperature=0)
    prompt = CONDENSE_PROMPT.format(history=history_to_text(history[-6:]), question=question)
    try:
        res = await llm.ainvoke(prompt)
        rewritten = (res.content or "").strip().strip('"')
        return rewritten or question
    except Exception:
        return question


def excerpts_markdown(docs: Sequence[Document], limit: int = 700) -> str:
    """Extraits numérotés affichés dans l'étape dépliable "Recherche dans le document"."""
    blocks = []
    for i, d in enumerate(docs, start=1):
        text = d.page_content.strip().replace("\n", " ")
        if len(text) > limit:
            text = text[:limit].rsplit(" ", 1)[0] + "..."
        blocks.append(f"**[{i}] {d.metadata.get('source', 'document')}, page {d.metadata.get('page', '?')}**\n\n> {text}")
    return "\n\n".join(blocks) if blocks else "Aucun extrait trouvé."


def sources_line(docs: Sequence[Document], indices: Sequence[int]) -> str:
    labels = [
        f"[{i}] {docs[i - 1].metadata.get('source', 'document')}, p. {docs[i - 1].metadata.get('page', '?')}"
        for i in indices
    ]
    return "\n\n**Sources :** " + " · ".join(labels)


async def answer(question: str, command: Optional[str]) -> None:
    index = get_index()
    s = current_settings()
    profile = cl.user_session.get("chat_profile") or DEFAULT_PROFILE
    if profile not in PROFILE_STYLES:
        profile = DEFAULT_PROFILE
    history: List[dict] = cl.user_session.get("history") or []
    cmd = COMMANDS.get(command or "")

    # 1) Récupération des extraits
    async with cl.Step(name="Recherche dans le document", type="tool", show_input=False) as step:
        try:
            if cmd and cmd["overview"]:
                prompt_question = cmd["task"]
                if question:
                    prompt_question += f"\n\nPrécision de l'utilisateur : {question}"
                step.input = f"Vue d'ensemble ({command})"
                docs = await cl.make_async(index.overview)(max(12, s["top_k"] * 2))
            else:
                prompt_question = question or "Explique les notions techniques principales du document."
                if cmd:
                    prompt_question = f"{cmd['task']}\n\nDemande : {prompt_question}"
                query = await condense_question(question or prompt_question, history, s["model"])
                step.input = query
                docs = await cl.make_async(index.search)(query, s["top_k"])
        except Exception as exc:
            step.output = "Échec de la recherche."
            await cl.Message(content=error_text(exc)).send()
            return
        step.output = excerpts_markdown(docs)

    # 2) Génération en streaming
    messages = build_messages(
        prompt_question, docs, history[-settings.history_turns * 2:], profile, index.documents()
    )
    llm = get_llm(s["model"], s["temperature"])
    msg = cl.Message(content="", metadata={"rag_answer": True})
    try:
        async for chunk in llm.astream(messages):
            if chunk.content:
                await msg.stream_token(chunk.content)
    except Exception as exc:
        await msg.stream_token(("\n\n" if msg.content else "") + error_text(exc))
        await msg.send()
        return

    answer_text = msg.content

    # 3) Sources (le détail des extraits est dans l'étape "Recherche dans le document")
    if s["show_sources"] and docs:
        indices = cited_indices(answer_text, len(docs)) or list(range(1, len(docs) + 1))
        await msg.stream_token(sources_line(docs, indices))
    await msg.send()

    # 4) Mémoire conversationnelle
    history.append({"role": "user", "content": question or (command or "")})
    history.append({"role": "assistant", "content": answer_text})
    cl.user_session.set("history", history[-settings.history_turns * 2:])


async def handle(question: str, files: Sequence, command: Optional[str]) -> None:
    if files:
        await index_files(files)
    if not question and not command:
        return
    if not has_documents() and not await ask_for_pdf():
        return
    await answer(question, command)


@cl.on_message
async def on_message(message: cl.Message):
    files = [e for e in (message.elements or []) if is_pdf(e)]
    ignored = [e.name for e in (message.elements or []) if not is_pdf(e)]
    if ignored:
        await cl.Message(content=f"Fichiers ignorés (PDF uniquement) : {', '.join(ignored)}").send()
    await handle(message.content.strip(), files, message.command)


# ---------------------------------------------------------------------------
# Micro : transcription locale puis question
# ---------------------------------------------------------------------------
@cl.on_audio_start
async def on_audio_start():
    if not audio.available():
        await cl.Message(content="La transcription vocale n'est pas installée (`pip install faster-whisper`).").send()
        return False
    cl.user_session.set("audio_buffer", bytearray())
    return True


@cl.on_audio_chunk
async def on_audio_chunk(chunk: cl.InputAudioChunk):
    buf: Optional[bytearray] = cl.user_session.get("audio_buffer")
    if buf is not None:
        buf.extend(chunk.data)


@cl.on_audio_end
async def on_audio_end():
    buf: Optional[bytearray] = cl.user_session.get("audio_buffer")
    cl.user_session.set("audio_buffer", None)
    sample_rate = cl_config.features.audio.sample_rate
    if not buf or len(buf) < sample_rate:  # moins de 0,5 s
        return
    try:
        wav = audio.pcm16_to_wav(bytes(buf), sample_rate)
        text = await cl.make_async(audio.transcribe)(wav)
    except Exception as exc:
        await cl.Message(content=f"Transcription impossible : {exc}").send()
        return
    if not text:
        await cl.Message(content="Je n'ai rien compris, pouvez-vous répéter ?").send()
        return
    user = cl.user_session.get("user")
    await cl.Message(content=text, type="user_message",
                     author=getattr(user, "identifier", "Vous")).send()
    await handle(text, [], None)
