"""Hybrid chunk index: Chroma vectors + BM25, fused with RRF (PRD §6.2). Owner: P2.

Layout under ``settings.INDEX_DIR`` (read at call time, so tests can monkeypatch it):
- ``chunks/<paper_id>.json``: every chunk of a paper (text chunks + figure/table cards as chunks)
  plus the paper title. Source of truth for get_chunks / get_paper_chunks / BM25.
- ``chroma/``: Chroma persistent store, collection ``chunks`` (cosine, normalized embeddings).

Re-indexing a paper replaces all of its previous chunks; other papers are kept.
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from researchiq.config import settings
from researchiq.ingest.chunk import embed_text
from researchiq.ingest.file_gate import scan_injection
from researchiq.schemas import Chunk, FigureCard, ScoredChunk

log = logging.getLogger("researchiq.index")

RRF_K = 60
COLLECTION = "chunks"
_BATCH = 500
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# In-memory cache of the JSON store, keyed by index dir; invalidated by file mtimes.
_cache: dict[str, Any] = {"key": None, "sig": None, "chunks": [], "titles": {}, "bm25": None, "tokens": []}


# ---------------------------------------------------------------- helpers
def _chunks_dir() -> Path:
    return Path(settings.INDEX_DIR) / "chunks"


@lru_cache(maxsize=2)
def _model(name: str):  # type: ignore[no-untyped-def]
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def _embed(texts: list[str]) -> list[list[float]]:
    model = _model(settings.EMBEDDING_MODEL)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return [v.tolist() for v in vecs]


@lru_cache(maxsize=8)
def _client(path: str):  # type: ignore[no-untyped-def]
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))


def _collection():  # type: ignore[no-untyped-def]
    client = _client(str((Path(settings.INDEX_DIR) / "chroma").resolve()))
    return client.get_or_create_collection(COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"})


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def card_to_chunk(card: FigureCard) -> Chunk:
    """Represent a figure/table card as a searchable Chunk (id = card.id)."""
    parts = [card.caption, card.description, *card.referring_paragraphs]
    text = "\n".join(p.strip() for p in parts if p and p.strip())
    return Chunk(
        id=card.id,
        paper_id=card.paper_id,
        page=card.page,
        section=card.label,
        type="table" if card.kind == "table" else "figure",
        text=text,
        suspicious=scan_injection(text),
    )


def _catalogue_titles() -> dict[str, str]:
    try:
        from researchiq.catalogue import load_catalogue

        return {m.paper_id: m.title for m in load_catalogue()}
    except Exception:  # NotImplementedError / missing csv: titles are optional
        return {}


def _load() -> dict[str, Any]:
    """Load (or reuse) all stored chunks and the BM25 model."""
    d = _chunks_dir()
    files = sorted(d.glob("*.json")) if d.is_dir() else []
    sig = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    key = str(d.resolve())
    if _cache["key"] == key and _cache["sig"] == sig:
        return _cache
    chunks: list[Chunk] = []
    titles: dict[str, str] = {}
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            titles[data["paper_id"]] = data.get("title") or data["paper_id"]
            chunks.extend(Chunk.model_validate(c) for c in data.get("chunks", []))
        except Exception:
            log.warning("skipping unreadable index file %s", f.name, exc_info=True)
    tokens = [_tokenize(embed_text(c.text, titles.get(c.paper_id), c.section)) for c in chunks]
    bm25 = None
    if chunks:
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi(tokens)
    _cache.update(key=key, sig=sig, chunks=chunks, titles=titles, bm25=bm25, tokens=tokens)
    return _cache


# ---------------------------------------------------------------- public API
def list_paper_ids() -> list[str]:
    """Paper ids currently in the index (internal helper for the pipeline)."""
    d = _chunks_dir()
    return sorted(f.stem for f in d.glob("*.json")) if d.is_dir() else []


def build_index(chunks: list[Chunk], cards: list[FigureCard], *, titles: dict[str, str] | None = None) -> None:
    """Add papers to the vector + BM25 index, replacing any previous chunks of the same papers.

    Each FigureCard is indexed as a Chunk (id = card.id, type "figure"/"table").
    ``titles`` (paper_id -> title) is optional and used for the embedding context prefix.
    """
    all_chunks = list(chunks) + [card_to_chunk(c) for c in cards]
    if not all_chunks:
        return
    by_paper: dict[str, list[Chunk]] = {}
    for c in all_chunks:
        by_paper.setdefault(c.paper_id, []).append(c)

    existing = _load()["titles"]
    catalogue = _catalogue_titles() if not titles or set(by_paper) - set(titles) else {}
    titles = dict(titles or {})
    for pid in by_paper:
        titles.setdefault(pid, existing.get(pid) or catalogue.get(pid) or pid)

    coll = _collection()
    d = _chunks_dir()
    d.mkdir(parents=True, exist_ok=True)
    for pid, items in by_paper.items():
        # de-duplicate ids, last one wins
        unique = list({c.id: c for c in items}.values())
        try:
            coll.delete(where={"paper_id": pid})
        except Exception:
            log.debug("nothing to delete for %s", pid, exc_info=True)
        docs = [embed_text(c.text, titles[pid], c.section) for c in unique]
        for start in range(0, len(unique), _BATCH):
            batch = unique[start : start + _BATCH]
            batch_docs = docs[start : start + _BATCH]
            coll.add(
                ids=[c.id for c in batch],
                embeddings=_embed(batch_docs),
                documents=batch_docs,
                metadatas=[
                    {"paper_id": c.paper_id, "page": c.page, "section": c.section or "", "type": c.type}
                    for c in batch
                ],
            )
        payload = {"paper_id": pid, "title": titles[pid], "chunks": [c.model_dump() for c in unique]}
        tmp = d / f"{pid}.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(d / f"{pid}.json")
    _cache["sig"] = None  # force reload on next read


def _where(paper_ids: list[str] | None, types: list[str] | None) -> dict[str, Any] | None:
    conds: list[dict[str, Any]] = []
    if paper_ids:
        conds.append({"paper_id": {"$in": list(paper_ids)}})
    if types:
        conds.append({"type": {"$in": list(types)}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def search(
    query: str,
    k: int = 8,
    paper_ids: list[str] | None = None,
    types: list[str] | None = None,
) -> list[ScoredChunk]:
    """Hybrid BM25 + vector search fused with RRF (k=60). Best first; score = fused RRF score."""
    state = _load()
    chunks: list[Chunk] = state["chunks"]
    if not chunks or not query.strip() or k <= 0:
        return []
    allowed = [
        i
        for i, c in enumerate(chunks)
        if (not paper_ids or c.paper_id in paper_ids) and (not types or c.type in types)
    ]
    if not allowed:
        return []
    by_id = {c.id: i for i, c in enumerate(chunks)}
    n_candidates = min(len(allowed), max(k * 4, 40))

    # BM25 ranking (only documents with a positive score)
    bm25_rank: list[int] = []
    q_tokens = _tokenize(query)
    if q_tokens and state["bm25"] is not None:
        scores = state["bm25"].get_scores(q_tokens)
        hits = [i for i in allowed if scores[i] > 0]
        hits.sort(key=lambda i: scores[i], reverse=True)
        bm25_rank = hits[:n_candidates]

    # Vector ranking via Chroma
    vec_rank: list[int] = []
    try:
        res = _collection().query(
            query_embeddings=_embed([query]),
            n_results=n_candidates,
            where=_where(paper_ids, types),
            include=["distances"],
        )
        for cid in res.get("ids", [[]])[0]:
            if cid in by_id:
                vec_rank.append(by_id[cid])
    except Exception:
        log.warning("vector search failed; using BM25 only", exc_info=True)

    fused: dict[int, float] = {}
    for ranking in (bm25_rank, vec_rank):
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
    best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [ScoredChunk(chunk=chunks[i], score=s) for i, s in best]


def get_chunks(ids: list[str]) -> list[Chunk]:
    """Fetch chunks by id in the given order; unknown ids are skipped."""
    by_id = {c.id: c for c in _load()["chunks"]}
    return [by_id[i] for i in ids if i in by_id]


def get_paper_chunks(paper_id: str, sections: list[str] | None = None) -> list[Chunk]:
    """All chunks of a paper in document order (text first, then cards).

    ``sections`` filters by case-insensitive substring match on Chunk.section.
    """
    wanted = [s.lower() for s in sections] if sections else None
    out = []
    for c in _load()["chunks"]:
        if c.paper_id != paper_id:
            continue
        if wanted is not None and not (c.section and any(w in c.section.lower() for w in wanted)):
            continue
        out.append(c)
    return out


def get_title(paper_id: str) -> str | None:
    """Stored title of an indexed paper (internal helper)."""
    return _load()["titles"].get(paper_id)
