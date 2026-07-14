"""
ingestion/entity_extractor.py
------------------------------
Extract named entities from chunks using spaCy and build an entity→chunk
mapping stored as JSON in data/graphs/.

Output JSON schema (entity_map.json):
{
  "entities": {
    "<entity_text>": {
      "label": "ORG" | "PERSON" | "GPE" | "DATE" | ...,
      "chunk_ids": ["uuid1", "uuid2", ...]
    }
  },
  "chunk_entities": {
    "<chunk_id>": ["entity_text1", "entity_text2", ...]
  }
}
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import spacy

if TYPE_CHECKING:
    from ingestion.chunker import Chunk

# ── Config ─────────────────────────────────────────────────────────────────────
_SPACY_MODEL = "en_core_web_sm"
_GRAPH_DIR = os.getenv("GRAPH_DIR", "data/graphs")
_ENTITY_MAP_FILE = "entity_map.json"

# Labels to keep (filter out noisy / low-value labels)
_KEEP_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE", "DATE", "MONEY", "PERCENT",
}

# ── Singleton nlp pipeline ─────────────────────────────────────────────────────
_nlp: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(_SPACY_MODEL, disable=["parser", "lemmatizer"])
        except OSError:
            raise OSError(
                f"spaCy model '{_SPACY_MODEL}' not found. "
                f"Run: python -m spacy download {_SPACY_MODEL}"
            )
    return _nlp


@dataclass
class EntityMap:
    """Container for bi-directional entity ↔ chunk mappings."""

    # entity_text → {label, chunk_ids}
    entities: dict[str, dict] 
    # chunk_id → [entity_texts]
    chunk_entities: dict[str, list[str]]

    def to_dict(self) -> dict:
        return {
            "entities": self.entities,
            "chunk_entities": self.chunk_entities,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EntityMap":
        return cls(
            entities=data.get("entities", {}),
            chunk_entities=data.get("chunk_entities", {}),
        )


# ── Public API ─────────────────────────────────────────────────────────────────

def extract_entities(chunks: list["Chunk"]) -> EntityMap:
    """Run spaCy NER over all chunks and build entity↔chunk mappings.

    Args:
        chunks: List of Chunk objects from ``ingestion.chunker``.

    Returns:
        :class:`EntityMap` with populated entity and chunk-entity maps.
    """
    nlp = _get_nlp()

    entities: dict[str, dict] = {}
    chunk_entities: dict[str, list[str]] = defaultdict(list)

    # Batch process for speed
    texts = [c.text for c in chunks]
    ids = [c.id for c in chunks]

    for chunk_id, doc in zip(ids, nlp.pipe(texts, batch_size=32)):
        seen_in_chunk: set[str] = set()

        for ent in doc.ents:
            if ent.label_ not in _KEEP_LABELS:
                continue
            ent_text = ent.text.strip()
            if not ent_text or ent_text in seen_in_chunk:
                continue

            seen_in_chunk.add(ent_text)

            if ent_text not in entities:
                entities[ent_text] = {"label": ent.label_, "chunk_ids": []}
            if chunk_id not in entities[ent_text]["chunk_ids"]:
                entities[ent_text]["chunk_ids"].append(chunk_id)

            chunk_entities[chunk_id].append(ent_text)

    return EntityMap(
        entities=entities,
        chunk_entities=dict(chunk_entities),
    )


def save_entity_map(entity_map: EntityMap, filename: str = _ENTITY_MAP_FILE) -> str:
    """Persist the entity map as JSON to ``data/graphs/``.

    Args:
        entity_map: Populated EntityMap instance.
        filename:   Output filename (relative to graph dir).

    Returns:
        Absolute path to the saved file.
    """
    os.makedirs(_GRAPH_DIR, exist_ok=True)
    out_path = str(Path(_GRAPH_DIR) / filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entity_map.to_dict(), f, indent=2, ensure_ascii=False)
    return out_path


def load_entity_map(filename: str = _ENTITY_MAP_FILE) -> EntityMap:
    """Load a previously saved entity map from disk.

    Args:
        filename: Filename relative to graph dir.

    Returns:
        Populated :class:`EntityMap`.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    in_path = Path(_GRAPH_DIR) / filename
    if not in_path.exists():
        raise FileNotFoundError(f"Entity map not found: {in_path}")
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return EntityMap.from_dict(data)
