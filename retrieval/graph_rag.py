"""
retrieval/graph_rag.py
----------------------
Entity-graph-based retrieval using NetworkX.

Workflow:
  1. Build a graph from the entity map (entity_extractor output).
  2. Given a query, extract entities from it using spaCy.
  3. Traverse up to N hops from query entities to find related chunks.
  4. Return chunks ranked by graph proximity.
"""

from __future__ import annotations

import re
from typing import Any

import networkx as nx
import spacy

from ingestion.entity_extractor import EntityMap

# ── Singleton nlp ──────────────────────────────────────────────────────────────
_nlp: spacy.language.Language | None = None
_KEEP_LABELS = {
    "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE", "DATE", "MONEY",
}


def _get_nlp() -> spacy.language.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    return _nlp


# ── Graph Construction ─────────────────────────────────────────────────────────

def build_graph(entity_map: EntityMap) -> nx.Graph:
    """Build an undirected entity-chunk bipartite graph.

    Node types:
      - ``entity``  nodes: labelled with ``{"type": "entity", "label": NER_LABEL}``
      - ``chunk``   nodes: labelled with ``{"type": "chunk"}``

    Edges connect each entity to all chunks it appears in.

    Args:
        entity_map: Populated :class:`~ingestion.entity_extractor.EntityMap`.

    Returns:
        NetworkX undirected graph.
    """
    G = nx.Graph()

    for ent_text, info in entity_map.entities.items():
        G.add_node(ent_text, type="entity", label=info["label"])
        for chunk_id in info["chunk_ids"]:
            G.add_node(chunk_id, type="chunk")
            G.add_edge(ent_text, chunk_id)

    return G


def _extract_query_entities(query: str) -> list[str]:
    """Run spaCy NER on the query to find entity mentions."""
    nlp = _get_nlp()
    doc = nlp(query)
    return [
        ent.text.strip()
        for ent in doc.ents
        if ent.label_ in _KEEP_LABELS and ent.text.strip()
    ]


# ── Retrieval ──────────────────────────────────────────────────────────────────

def graph_search(
    query: str,
    graph: nx.Graph,
    entity_map: EntityMap,
    chunks_by_id: dict[str, dict[str, Any]],
    k: int = 10,
    max_hops: int = 2,
) -> list[dict[str, Any]]:
    """Traverse the entity graph to retrieve chunks related to the query.

    Args:
        query:         Natural-language query string.
        graph:         Pre-built NetworkX graph from :func:`build_graph`.
        entity_map:    Entity map (for direct entity lookups).
        chunks_by_id:  Dict of ``{chunk_id: {id, text, metadata}}``.
        k:             Max number of chunk results to return.
        max_hops:      Maximum graph traversal depth from query entities.

    Returns:
        List of result dicts ``{id, text, metadata, score}`` sorted by
        descending proximity score (closer = higher).
    """
    query_entities = _extract_query_entities(query)

    # Fuzzy fallback: token-level substring match against known entities
    if not query_entities:
        query_tokens = set(re.findall(r"\b\w+\b", query.lower()))
        for ent_text in entity_map.entities:
            if any(tok in ent_text.lower() for tok in query_tokens):
                query_entities.append(ent_text)

    scored: dict[str, float] = {}

    for entity in query_entities:
        # Try exact match first, then case-insensitive fallback
        graph_entity = entity
        if entity not in graph:
            # Case-insensitive lookup against graph nodes
            entity_lower = entity.lower()
            matches = [n for n in graph if n.lower() == entity_lower
                       and graph.nodes[n].get("type") == "entity"]
            if matches:
                graph_entity = matches[0]
            else:
                continue

        # BFS up to max_hops from entity node, collect chunk nodes
        for node_id, distance in nx.single_source_shortest_path_length(
            graph, graph_entity, cutoff=max_hops
        ).items():
            node_data = graph.nodes.get(node_id, {})
            if node_data.get("type") != "chunk":
                continue
            # Score: inverse of distance (nodes 1 hop away score higher)
            proximity = 1.0 / (distance + 1)
            scored[node_id] = max(scored.get(node_id, 0.0), proximity)

    # Sort by score descending, return top-k available chunks
    ranked_ids = sorted(scored, key=lambda cid: scored[cid], reverse=True)[:k]

    results = []
    for chunk_id in ranked_ids:
        if chunk_id in chunks_by_id:
            chunk = chunks_by_id[chunk_id]
            results.append(
                {
                    "id": chunk_id,
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata", {}),
                    "score": scored[chunk_id],
                }
            )

    return results
