"""Cœur RAG : extraction PDF, indexation Chroma par conversation, recherche, prompts."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import settings

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class PrefixedOllamaEmbeddings(OllamaEmbeddings):
    """nomic-embed-text attend des préfixes de tâche (meilleure qualité de recherche)."""

    def _use_prefix(self) -> bool:
        return "nomic" in self.model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self._use_prefix():
            texts = [f"search_document: {t}" for t in texts]
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if self._use_prefix():
            text = f"search_query: {text}"
        return super().embed_query(text)


def get_embeddings() -> OllamaEmbeddings:
    return PrefixedOllamaEmbeddings(
        model=settings.embed_model, base_url=settings.ollama_base_url
    )


def get_llm(model: str, temperature: float) -> ChatOllama:
    return ChatOllama(
        model=model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=settings.num_ctx,
    )


async def list_ollama_models() -> List[str]:
    """Modèles de chat installés dans Ollama (les modèles d'embedding sont exclus)."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{settings.ollama_base_url}/api/tags")
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []
    return sorted(n for n in names if "embed" not in n.lower())


# ---------------------------------------------------------------------------
# Extraction & indexation
# ---------------------------------------------------------------------------


@dataclass
class IndexReport:
    filename: str
    pages: int
    chunks: int
    empty_pages: int


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)          # césures de fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(path: Path, filename: str) -> tuple[List[Document], int]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # pragma: no cover
            raise ValueError("PDF protégé par mot de passe") from exc
    docs: List[Document] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception:
            text = ""
        if text:
            docs.append(Document(page_content=text, metadata={"source": filename, "page": i}))
    return docs, len(reader.pages)


class ThreadIndex:
    """Base vectorielle Chroma persistée, une par conversation (thread)."""

    COLLECTION = "pdf_chunks"

    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.directory = settings.chroma_dir / thread_id
        self.store = Chroma(
            collection_name=self.COLLECTION,
            embedding_function=get_embeddings(),
            persist_directory=str(self.directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    # -- écriture -----------------------------------------------------------
    def add_pdf(self, path: Path, filename: str, chunk_size: int, chunk_overlap: int) -> IndexReport:
        pages, n_pages = load_pdf_pages(path, filename)
        if not pages:
            return IndexReport(filename, n_pages, 0, n_pages)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=min(chunk_overlap, chunk_size // 2),
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(pages)
        for n, chunk in enumerate(chunks):
            chunk.metadata["chunk"] = n
        self.store.add_documents(chunks)
        return IndexReport(filename, n_pages, len(chunks), n_pages - len(pages))

    # -- lecture ------------------------------------------------------------
    def _all_metadatas(self) -> List[dict]:
        return self.store.get(include=["metadatas"]).get("metadatas") or []

    def is_empty(self) -> bool:
        return self.store._collection.count() == 0

    def documents(self) -> List[str]:
        seen: dict[str, None] = {}
        for m in self._all_metadatas():
            seen.setdefault(m.get("source", "?"), None)
        return list(seen)

    def search(self, query: str, k: int) -> List[Document]:
        """MMR : pertinence + diversité des extraits."""
        n = self.store._collection.count()
        if n == 0:
            return []
        k = min(k, n)
        return self.store.max_marginal_relevance_search(
            query, k=k, fetch_k=min(max(k * 4, 20), n), lambda_mult=0.7
        )

    def overview(self, max_chunks: int = 14) -> List[Document]:
        """Échantillon d'extraits répartis sur tout le(s) document(s) (résumé, quiz…)."""
        data = self.store.get(include=["documents", "metadatas"])
        items = sorted(
            zip(data["documents"], data["metadatas"]),
            key=lambda x: (x[1].get("source", ""), x[1].get("page", 0), x[1].get("chunk", 0)),
        )
        if not items:
            return []
        step = max(1, len(items) / max_chunks)
        picked = [items[int(i * step)] for i in range(min(max_chunks, len(items)))]
        return [Document(page_content=t, metadata=m) for t, m in picked]

    def delete(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def delete_thread_data(thread_id: str) -> None:
    shutil.rmtree(settings.chroma_dir / thread_id, ignore_errors=True)
    shutil.rmtree(settings.uploads_dir / thread_id, ignore_errors=True)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PROFILE_STYLES = {
    "Smart PDF Assistant": "Sois précis, factuel et concis.",
    "Mode pédagogue": (
        "Explique comme à un étudiant : définis les termes techniques, donne des exemples "
        "concrets ou des analogies, et termine par un court récapitulatif."
    ),
    "Mode analyste": (
        "Adopte un ton d'analyste : structure la réponse en sections, utilise des tableaux "
        "Markdown pour comparer, mets en évidence chiffres, limites et hypothèses."
    ),
}

SYSTEM_PROMPT = """Tu es {app_name}, un assistant qui répond aux questions à partir des documents PDF fournis par l'utilisateur.

Règles :
- Appuie-toi uniquement sur les extraits numérotés ci-dessous. Si l'information n'y figure pas, dis-le clairement au lieu d'inventer.
- Cite tes sources avec leur numéro entre crochets juste après l'affirmation concernée, par exemple [1] ou [2][4].
- Réponds dans la langue de la question de l'utilisateur, en Markdown clair.
- {style}

Documents chargés : {documents}

Extraits :
{context}"""

CONDENSE_PROMPT = """Voici une conversation puis une question de suivi.
Reformule la question de suivi en une question autonome et complète, compréhensible sans l'historique, dans la même langue.
Ne réponds pas à la question : renvoie uniquement la question reformulée.

Historique :
{history}

Question de suivi : {question}
Question autonome :"""

COMMANDS = {
    "Résumé": {
        "icon": "file-text",
        "description": "Résumé structuré du ou des PDF",
        "task": (
            "Rédige un résumé structuré du ou des documents : objectif, idées principales "
            "(sous forme de puces), résultats ou conclusions. Environ 250 mots."
        ),
        "overview": True,
    },
    "Points-clés": {
        "icon": "sparkles",
        "description": "Les points essentiels à retenir",
        "task": "Liste les 7 à 10 points clés à retenir du ou des documents, chacun en une ou deux phrases.",
        "overview": True,
    },
    "Quiz": {
        "icon": "circle-help",
        "description": "Quiz de révision (QCM) sur le document",
        "task": (
            "Crée un quiz de 5 questions à choix multiples (4 options A–D) portant sur le contenu "
            "du ou des documents. Donne les réponses correctes avec une courte justification à la fin, "
            "dans une section « Corrigé »."
        ),
        "overview": True,
    },
    "Expliquer": {
        "icon": "lightbulb",
        "description": "Expliquer simplement un passage ou une notion",
        "task": (
            "Explique simplement la notion ou le passage demandé (ou, à défaut, les notions techniques "
            "principales du document) : définition, exemple, pourquoi c'est important."
        ),
        "overview": False,
    },
}


def format_context(docs: Sequence[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "document")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{i}] ({src}, page {page})\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def history_to_messages(history: Sequence[dict]) -> List[BaseMessage]:
    out: List[BaseMessage] = []
    for turn in history:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        out.append(cls(content=turn["content"]))
    return out


def history_to_text(history: Sequence[dict]) -> str:
    return "\n".join(
        f"{'Utilisateur' if t['role'] == 'user' else 'Assistant'} : {t['content'][:600]}"
        for t in history
    )


def build_messages(
    question: str,
    docs: Sequence[Document],
    history: Sequence[dict],
    profile: str,
    documents: Sequence[str],
) -> List[BaseMessage]:
    system = SYSTEM_PROMPT.format(
        app_name=settings.app_name,
        style=PROFILE_STYLES.get(profile, PROFILE_STYLES["Smart PDF Assistant"]),
        documents=", ".join(documents) or "aucun",
        context=format_context(docs) or "(aucun extrait pertinent trouvé)",
    )
    return [SystemMessage(content=system), *history_to_messages(history), HumanMessage(content=question)]


def cited_indices(answer: str, n_docs: int) -> List[int]:
    """Numéros [n] réellement cités dans la réponse (dans l'ordre d'apparition)."""
    found: dict[int, None] = {}
    for m in re.finditer(r"\[(\d{1,2})\]", answer):
        i = int(m.group(1))
        if 1 <= i <= n_docs:
            found.setdefault(i, None)
    return list(found)
