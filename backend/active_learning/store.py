from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Optional
import uuid

AL_DATA_DIR = Path("data/active_learning")
AL_DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = AL_DATA_DIR / "active_learning.db"

DEFAULT_THRESHOLD = float(os.getenv("AL_CONFIDENCE_THRESHOLD", "0.80"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS review_items (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            model_type TEXT NOT NULL,
            predicted_label TEXT,
            confidence_score REAL NOT NULL,
            uncertainty_score REAL NOT NULL,
            confidence_threshold REAL NOT NULL,
            status TEXT NOT NULL,
            candidate_labels_json TEXT,
            prediction_payload_json TEXT NOT NULL,
            human_correction_json TEXT,
            used_for_training INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS training_runs (
            id TEXT PRIMARY KEY,
            model_type TEXT NOT NULL,
            samples_used INTEGER NOT NULL,
            classes_json TEXT,
            metrics_json TEXT,
            artifact_path TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def get_threshold() -> float:
    with _connect() as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = 'confidence_threshold'"
        ).fetchone()
    if row is None:
        return DEFAULT_THRESHOLD
    return float(row["value"])


def set_threshold(threshold: float) -> float:
    if not (0.0 < threshold <= 1.0):
        raise ValueError("confidence_threshold must be in (0.0, 1.0]")
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value) VALUES ('confidence_threshold', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(round(float(threshold), 4)),),
        )
        conn.commit()
    return round(float(threshold), 4)


def _deserialize_item(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "model_type": row["model_type"],
        "predicted_label": row["predicted_label"],
        "confidence_score": row["confidence_score"],
        "uncertainty_score": row["uncertainty_score"],
        "confidence_threshold": row["confidence_threshold"],
        "status": row["status"],
        "candidate_labels": json.loads(row["candidate_labels_json"])
        if row["candidate_labels_json"]
        else None,
        "prediction_payload": json.loads(row["prediction_payload_json"]),
        "human_correction": json.loads(row["human_correction_json"])
        if row["human_correction_json"]
        else None,
        "used_for_training": bool(row["used_for_training"]),
        "created_at": row["created_at"],
        "reviewed_at": row["reviewed_at"],
    }


def record_prediction(
    filename: str,
    model_type: str,
    scoring: dict[str, Any],
    prediction_payload: dict[str, Any],
    predicted_label: Optional[str] = None,
    candidate_labels: Optional[list[str]] = None,
    item_id: Optional[str] = None,
) -> dict[str, Any]:
    """Insert or update a prediction record in the Active Learning store."""
    record_id = item_id or f"al_{uuid.uuid4().hex[:12]}"
    now = _utc_now()
    status = scoring["status"]

    with _connect() as conn:
        if item_id:
            conn.execute(
                """
                UPDATE review_items
                SET predicted_label = ?,
                    confidence_score = ?,
                    uncertainty_score = ?,
                    confidence_threshold = ?,
                    status = ?,
                    candidate_labels_json = COALESCE(?, candidate_labels_json),
                    prediction_payload_json = ?
                WHERE id = ?
                """,
                (
                    predicted_label,
                    scoring["confidence_score"],
                    scoring["uncertainty_score"],
                    scoring["confidence_threshold"],
                    status,
                    json.dumps(candidate_labels) if candidate_labels is not None else None,
                    json.dumps(prediction_payload),
                    item_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO review_items (
                    id, filename, model_type, predicted_label,
                    confidence_score, uncertainty_score, confidence_threshold,
                    status, candidate_labels_json, prediction_payload_json,
                    human_correction_json, used_for_training, created_at, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, NULL)
                """,
                (
                    record_id,
                    filename,
                    model_type,
                    predicted_label,
                    scoring["confidence_score"],
                    scoring["uncertainty_score"],
                    scoring["confidence_threshold"],
                    status,
                    json.dumps(candidate_labels) if candidate_labels is not None else None,
                    json.dumps(prediction_payload),
                    now,
                ),
            )
        conn.commit()
        row = conn.execute("SELECT * FROM review_items WHERE id = ?", (record_id,)).fetchone()
    return _deserialize_item(row)


def get_queue(
    status: str = "pending_review",
    model_type: Optional[str] = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return review items ordered by highest uncertainty (lowest confidence) first."""
    clauses = []
    params: list[Any] = []
    if status != "all":
        clauses.append("status = ?")
        params.append(status)
    if model_type:
        clauses.append("model_type = ?")
        params.append(model_type)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        f"SELECT * FROM review_items {where_sql} "
        "ORDER BY uncertainty_score DESC, created_at DESC LIMIT ?"
    )
    params.append(max(1, limit))

    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_deserialize_item(r) for r in rows]


def get_item(item_id: str) -> Optional[dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM review_items WHERE id = ?", (item_id,)).fetchone()
    return _deserialize_item(row) if row else None


def save_human_review(
    item_id: str,
    status: str,
    human_correction: dict[str, Any],
) -> Optional[dict[str, Any]]:
    now = _utc_now()
    with _connect() as conn:
        conn.execute(
            """
            UPDATE review_items
            SET status = ?,
                human_correction_json = ?,
                used_for_training = 0,
                reviewed_at = ?
            WHERE id = ?
            """,
            (status, json.dumps(human_correction), now, item_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM review_items WHERE id = ?", (item_id,)).fetchone()
    return _deserialize_item(row) if row else None


def get_feedback_items(model_types: tuple[str, ...]) -> list[dict[str, Any]]:
    placeholders = ",".join("?" for _ in model_types)
    sql = (
        f"SELECT * FROM review_items WHERE model_type IN ({placeholders}) "
        "AND status IN ('corrected', 'approved') "
        "ORDER BY reviewed_at ASC"
    )
    with _connect() as conn:
        rows = conn.execute(sql, model_types).fetchall()
    return [_deserialize_item(r) for r in rows]


def mark_items_trained(item_ids: list[str]) -> None:
    if not item_ids:
        return
    placeholders = ",".join("?" for _ in item_ids)
    with _connect() as conn:
        conn.execute(
            f"UPDATE review_items SET used_for_training = 1 WHERE id IN ({placeholders})",
            item_ids,
        )
        conn.commit()


def record_training_run(
    model_type: str,
    samples_used: int,
    classes: list[str],
    metrics: dict[str, Any],
    artifact_path: Optional[str] = None,
) -> dict[str, Any]:
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    now = _utc_now()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO training_runs (
                id, model_type, samples_used, classes_json, metrics_json, artifact_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model_type,
                samples_used,
                json.dumps(classes),
                json.dumps(metrics),
                artifact_path,
                now,
            ),
        )
        conn.commit()
    return {
        "run_id": run_id,
        "model_type": model_type,
        "samples_used": samples_used,
        "classes": classes,
        "metrics": metrics,
        "artifact_path": artifact_path,
        "created_at": now,
    }


def get_stats() -> dict[str, Any]:
    with _connect() as conn:
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM review_items GROUP BY status"
        ).fetchall()
        model_rows = conn.execute(
            "SELECT model_type, status, COUNT(*) AS cnt FROM review_items GROUP BY model_type, status"
        ).fetchall()
        runs_rows = conn.execute(
            "SELECT * FROM training_runs ORDER BY created_at DESC LIMIT 10"
        ).fetchall()

    by_status = {r["status"]: r["cnt"] for r in status_rows}
    by_model: dict[str, dict[str, int]] = {}
    for r in model_rows:
        by_model.setdefault(r["model_type"], {})[r["status"]] = r["cnt"]

    recent_runs = [
        {
            "run_id": r["id"],
            "model_type": r["model_type"],
            "samples_used": r["samples_used"],
            "classes": json.loads(r["classes_json"]) if r["classes_json"] else [],
            "metrics": json.loads(r["metrics_json"]) if r["metrics_json"] else {},
            "created_at": r["created_at"],
        }
        for r in runs_rows
    ]

    return {
        "confidence_threshold": get_threshold(),
        "total_items": sum(by_status.values()),
        "by_status": by_status,
        "by_model": by_model,
        "recent_training_runs": recent_runs,
    }
