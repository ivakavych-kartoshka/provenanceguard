"""Module 1: Chunk-Level Verifiable Lineage Graph backed by SQLite + SHA-256."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple


@dataclass
class ChunkLineage:
    chunk_id: str
    doc_id: str
    source_id: str
    source_prior: float  # tau_0(s) in [0, 1]
    ingest_ts: float
    content_hash: str
    lineage_hash: str  # SHA256(content_hash | doc_id | source_id | transform_op)
    transform_op: str = "chunk_v1"


class LineageStore:
    """Stores and verifies chunk-level provenance and transformation lineage."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_lineage (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source_prior REAL NOT NULL,
                ingest_ts REAL NOT NULL,
                content_hash TEXT NOT NULL,
                lineage_hash TEXT NOT NULL,
                transform_op TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_source_id ON chunk_lineage(source_id)"
        )
        self.conn.commit()

    @staticmethod
    def compute_hashes(
        content: str,
        doc_id: str,
        source_id: str,
        transform_op: str = "chunk_v1",
    ) -> Tuple[str, str]:
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        payload = f"{content_hash}|{doc_id}|{source_id}|{transform_op}"
        lineage_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return content_hash, lineage_hash

    def add_chunk(
        self,
        chunk_id: str,
        doc_id: str,
        source_id: str,
        source_prior: float,
        content: str,
        ingest_ts: Optional[float] = None,
        transform_op: str = "chunk_v1",
        commit: bool = True,
    ) -> ChunkLineage:
        ts = float(ingest_ts if ingest_ts is not None else time.time())
        c_hash, l_hash = self.compute_hashes(content, doc_id, source_id, transform_op)
        record = ChunkLineage(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source_id=source_id,
            source_prior=float(max(0.0, min(1.0, source_prior))),
            ingest_ts=ts,
            content_hash=c_hash,
            lineage_hash=l_hash,
            transform_op=transform_op,
        )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO chunk_lineage
            (chunk_id, doc_id, source_id, source_prior, ingest_ts, content_hash, lineage_hash, transform_op)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.chunk_id,
                record.doc_id,
                record.source_id,
                record.source_prior,
                record.ingest_ts,
                record.content_hash,
                record.lineage_hash,
                record.transform_op,
            ),
        )
        if commit:
            self.conn.commit()
        return record

    def add_chunks_bulk(self, items: Iterable[dict]) -> None:
        for item in items:
            self.add_chunk(
                chunk_id=item["chunk_id"],
                doc_id=item["doc_id"],
                source_id=item["source_id"],
                source_prior=item["source_prior"],
                content=item["text"],
                ingest_ts=item.get("ingest_ts"),
                transform_op=item.get("transform_op", "chunk_v1"),
                commit=False,
            )
        self.conn.commit()

    def verify_and_get(
        self, chunk_id: str, content: str
    ) -> Tuple[Optional[ChunkLineage], float]:
        """Return (ChunkLineage, integrity_flag in {0.0, 1.0})."""
        row = self.conn.execute(
            """
            SELECT chunk_id, doc_id, source_id, source_prior, ingest_ts,
                   content_hash, lineage_hash, transform_op
            FROM chunk_lineage WHERE chunk_id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None, 0.0
        rec = ChunkLineage(*row)
        _, expected_lineage = self.compute_hashes(
            content, rec.doc_id, rec.source_id, rec.transform_op
        )
        integrity_flag = 1.0 if expected_lineage == rec.lineage_hash else 0.0
        return rec, integrity_flag

    @staticmethod
    def age_stability_factor(
        ingest_ts: float, now_ts: Optional[float] = None, half_life_days: float = 7.0
    ) -> float:
        """Mildly penalizes brand-new unvetted ingestions; approaches 1.0 as history stabilizes."""
        now = now_ts if now_ts is not None else time.time()
        age_days = max(0.0, (now - ingest_ts) / 86400.0)
        # Ranges from 0.85 (brand new) to 1.0 (established)
        return 0.85 + 0.15 * (1.0 - math.exp(-age_days / max(half_life_days, 1e-6)))

    def close(self) -> None:
        self.conn.close()
