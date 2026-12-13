"""Persistance locale : historique des conversations (SQLite) + fichiers (disque).

Chainlit fournit `SQLAlchemyDataLayer`, pensé pour PostgreSQL. Ce module :
  * crée le schéma SQLite au démarrage (idempotent) ;
  * adapte les types que SQLite ne connaît pas (listes, dictionnaires -> JSON) ;
  * stocke les éléments (sources, PDF) sur disque et les sert via /files/...
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Union

import aiofiles
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.data.storage_clients.base import BaseStorageClient

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    "id" TEXT PRIMARY KEY,
    "identifier" TEXT NOT NULL UNIQUE,
    "metadata" TEXT NOT NULL DEFAULT '{}',
    "createdAt" TEXT
);

CREATE TABLE IF NOT EXISTS threads (
    "id" TEXT PRIMARY KEY,
    "createdAt" TEXT,
    "name" TEXT,
    "userId" TEXT REFERENCES users("id") ON DELETE CASCADE,
    "userIdentifier" TEXT,
    "tags" TEXT,
    "metadata" TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    "id" TEXT PRIMARY KEY,
    "name" TEXT NOT NULL,
    "type" TEXT NOT NULL,
    "threadId" TEXT NOT NULL REFERENCES threads("id") ON DELETE CASCADE,
    "parentId" TEXT,
    "command" TEXT,
    "modes" TEXT,
    "streaming" INTEGER NOT NULL DEFAULT 0,
    "waitForAnswer" INTEGER,
    "isError" INTEGER,
    "metadata" TEXT,
    "tags" TEXT,
    "input" TEXT,
    "output" TEXT,
    "createdAt" TEXT,
    "start" TEXT,
    "end" TEXT,
    "generation" TEXT,
    "showInput" TEXT,
    "defaultOpen" INTEGER,
    "autoCollapse" INTEGER,
    "language" TEXT,
    "icon" TEXT,
    "indent" INTEGER
);

CREATE TABLE IF NOT EXISTS elements (
    "id" TEXT PRIMARY KEY,
    "threadId" TEXT REFERENCES threads("id") ON DELETE CASCADE,
    "type" TEXT,
    "chainlitKey" TEXT,
    "url" TEXT,
    "objectKey" TEXT,
    "name" TEXT NOT NULL,
    "display" TEXT,
    "size" TEXT,
    "language" TEXT,
    "page" INTEGER,
    "props" TEXT,
    "autoPlay" INTEGER,
    "playerConfig" TEXT,
    "forId" TEXT,
    "mime" TEXT
);

CREATE TABLE IF NOT EXISTS feedbacks (
    "id" TEXT PRIMARY KEY,
    "forId" TEXT NOT NULL,
    "threadId" TEXT,
    "value" INTEGER NOT NULL,
    "comment" TEXT
);

CREATE INDEX IF NOT EXISTS idx_steps_thread ON steps("threadId");
CREATE INDEX IF NOT EXISTS idx_elements_thread ON elements("threadId");
CREATE INDEX IF NOT EXISTS idx_threads_user ON threads("userId");
"""

# Colonnes (ou alias SQL) stockées en JSON texte et à redécoder en lecture.
# "props" est volontairement absent : Chainlit le décode lui-même.
_JSON_KEYS = {
    "tags", "thread_tags", "step_tags",
    "metadata", "thread_metadata", "step_metadata",
    "generation", "step_generation", "modes",
}


def init_sqlite(db_path: Path) -> None:
    """Crée le fichier et le schéma SQLite s'ils n'existent pas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA)


def element_owner(db_path: Path, object_key: str) -> str | None:
    """Id de l'utilisateur propriétaire du fil auquel appartient un élément stocké."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            'SELECT t."userId" FROM elements e JOIN threads t ON t."id" = e."threadId" '
            'WHERE e."objectKey" = ? LIMIT 1',
            (object_key,),
        ).fetchone()
    return row[0] if row else None


class SQLiteDataLayer(SQLAlchemyDataLayer):
    """SQLAlchemyDataLayer compatible SQLite (listes/dicts sérialisés en JSON)."""

    async def execute_sql(
        self, query: str, parameters: dict
    ) -> Union[List[Dict[str, Any]], int, None]:
        params = {
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            for k, v in (parameters or {}).items()
        }
        result = await super().execute_sql(query, params)
        if isinstance(result, list):
            for row in result:
                for key in _JSON_KEYS.intersection(row.keys()):
                    value = row[key]
                    if isinstance(value, str) and value[:1] in ("[", "{"):
                        try:
                            row[key] = json.loads(value)
                        except json.JSONDecodeError:
                            pass
        return result


class LocalStorageClient(BaseStorageClient):
    """Stocke les éléments Chainlit sur disque ; servis par la route /files/{key}."""

    def __init__(self, root: Path, url_prefix: str = "/files"):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.url_prefix = url_prefix.rstrip("/")

    def path_for(self, object_key: str) -> Path:
        path = (self.root / object_key).resolve()
        if self.root not in path.parents:
            raise ValueError("Clé d'objet invalide")
        return path

    async def upload_file(
        self,
        object_key: str,
        data: Union[bytes, str],
        mime: str = "application/octet-stream",
        overwrite: bool = True,
        content_disposition: str | None = None,
    ) -> Dict[str, Any]:
        path = self.path_for(object_key)
        if path.exists() and not overwrite:
            return {"object_key": object_key, "url": await self.get_read_url(object_key)}
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = data.encode("utf-8") if isinstance(data, str) else data
        async with aiofiles.open(path, "wb") as f:
            await f.write(payload)
        return {"object_key": object_key, "url": await self.get_read_url(object_key)}

    async def delete_file(self, object_key: str) -> bool:
        try:
            self.path_for(object_key).unlink(missing_ok=True)
            return True
        except Exception:
            return False

    async def get_read_url(self, object_key: str) -> str:
        return f"{self.url_prefix}/{object_key}"

    async def close(self) -> None:
        return None
