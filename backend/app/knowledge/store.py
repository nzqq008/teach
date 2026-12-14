from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.knowledge.indexer import build_kb_from_raw_document
from app.knowledge.models import KnowledgeBase


class KnowledgeStore:
    """Manages built-in TutorBench 5-domain KBs plus user-uploaded custom KBs."""

    def __init__(self, data_dir: Path, builtin_kbs: list[KnowledgeBase] | None = None) -> None:
        self.custom_dir = data_dir / "custom_kbs"
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self._kbs: dict[str, KnowledgeBase] = {}
        for kb in builtin_kbs or []:
            self._kbs[kb.kb_id] = kb
        self._load_custom()

    def _load_custom(self) -> None:
        for path in self.custom_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                kb = KnowledgeBase.model_validate(data)
                self._kbs[kb.kb_id] = kb
            except Exception:
                continue

    def register_builtin(self, kbs: list[KnowledgeBase]) -> None:
        for kb in kbs:
            self._kbs[kb.kb_id] = kb

    def list_kbs(self) -> list[KnowledgeBase]:
        return list(self._kbs.values())

    def get(self, kb_id: str) -> KnowledgeBase | None:
        return self._kbs.get(kb_id)

    def ingest_custom_document(
        self,
        *,
        kb_id: str,
        name: str,
        domain: str,
        description: str,
        doc_title: str,
        raw_content: str,
        source_ref: str = "User Upload",
    ) -> KnowledgeBase:
        doc_id = f"{kb_id}_doc1"
        kb = build_kb_from_raw_document(
            kb_id=kb_id,
            name=name,
            domain=domain or "Custom",
            description=description or f"Uploaded learning workspace: {name}",
            doc_id=doc_id,
            doc_title=doc_title,
            raw_content=raw_content,
            source_ref=source_ref,
        )
        self._kbs[kb.kb_id] = kb
        (self.custom_dir / f"{kb.kb_id}.json").write_text(
            kb.model_dump_json(indent=2), encoding="utf-8"
        )
        return kb

    def graph_payload(self, kb_id: str) -> dict[str, Any]:
        kb = self.get(kb_id)
        if not kb:
            raise KeyError(f"Unknown KB: {kb_id}")
        return {
            "kb_id": kb.kb_id,
            "name": kb.name,
            "domain": kb.domain,
            "nodes": [c.model_dump() for c in kb.concepts],
            "edges": [e.model_dump() for e in kb.edges],
        }
