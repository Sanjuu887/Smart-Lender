"""SQLite persistence layer for Smart Lender prediction history and portfolio analytics."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from app.config import DB_PATH

_SORT_COLUMN_MAP = {
    "date": "created_at",
    "income": "applicant_income",
    "loan": "loan_amount",
    "score": "prediction_score",
    "risk": "risk_category",
    "name": "applicant_name",
}


class AssessmentDatabase:
    """Thread-safe lightweight SQLite repository for loan risk assessments."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_number TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    applicant_name TEXT DEFAULT '',
                    email_address TEXT DEFAULT '',
                    phone_number TEXT DEFAULT '',
                    age INTEGER,
                    gender TEXT NOT NULL,
                    married TEXT NOT NULL,
                    dependents TEXT NOT NULL,
                    education TEXT NOT NULL,
                    self_employed TEXT NOT NULL,
                    property_area TEXT NOT NULL,
                    applicant_income REAL NOT NULL,
                    coapplicant_income REAL NOT NULL,
                    loan_amount REAL NOT NULL,
                    loan_term REAL NOT NULL,
                    credit_history INTEGER NOT NULL,
                    prediction INTEGER NOT NULL,
                    result_label TEXT NOT NULL,
                    prediction_score REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    loan_to_income_ratio REAL,
                    estimated_emi REAL,
                    emi_to_income_ratio REAL,
                    shap_json TEXT,
                    summary_json TEXT,
                    raw_inputs_json TEXT,
                    model_version TEXT DEFAULT '2.0.0'
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assessments_created_at ON assessments (created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assessments_risk ON assessments (risk_category);"
            )

    def save_assessment(self, record: dict[str, Any]) -> int:
        """Persist a completed loan risk assessment and return its database row ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO assessments (
                    reference_number, created_at, applicant_name, email_address, phone_number,
                    age, gender, married, dependents, education, self_employed, property_area,
                    applicant_income, coapplicant_income, loan_amount, loan_term, credit_history,
                    prediction, result_label, prediction_score, risk_category,
                    loan_to_income_ratio, estimated_emi, emi_to_income_ratio,
                    shap_json, summary_json, raw_inputs_json, model_version
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                );
                """,
                (
                    record["reference_number"],
                    record["created_at"],
                    record.get("applicant_name", ""),
                    record.get("email_address", ""),
                    record.get("phone_number", ""),
                    record.get("age"),
                    record["gender"],
                    record["married"],
                    record["dependents"],
                    record["education"],
                    record["self_employed"],
                    record["property_area"],
                    float(record["applicant_income"]),
                    float(record["coapplicant_income"]),
                    float(record["loan_amount"]),
                    float(record["loan_term"]),
                    int(record["credit_history"]),
                    int(record["prediction"]),
                    record["result_label"],
                    float(record["prediction_score"]),
                    record["risk_category"],
                    record.get("loan_to_income_ratio"),
                    record.get("estimated_emi"),
                    record.get("emi_to_income_ratio"),
                    json.dumps(record.get("shap_data", {})),
                    json.dumps(record.get("summary_data", {})),
                    json.dumps(record.get("raw_inputs", {})),
                    record.get("model_version", "2.0.0"),
                ),
            )
            return int(cursor.lastrowid)

    def _hydrate_row(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for json_col, out_key in (
            ("shap_json", "shap_data"),
            ("summary_json", "summary_data"),
            ("raw_inputs_json", "raw_inputs"),
        ):
            raw = item.pop(json_col, None)
            try:
                item[out_key] = json.loads(raw) if raw else {}
            except (TypeError, ValueError):
                item[out_key] = {}
        return item

    def get_assessment(self, identifier: str | int) -> dict[str, Any] | None:
        """Retrieve a single assessment by numeric ID or reference number."""
        with self._connect() as conn:
            if str(identifier).isdigit():
                row = conn.execute(
                    "SELECT * FROM assessments WHERE id = ? OR reference_number = ? LIMIT 1;",
                    (int(identifier), str(identifier)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM assessments WHERE reference_number = ? LIMIT 1;",
                    (str(identifier),),
                ).fetchone()
        return self._hydrate_row(row) if row else None

    def list_assessments(
        self,
        *,
        search: str = "",
        prediction: str = "",
        risk: str = "",
        sort_by: str = "date",
        sort_dir: str = "desc",
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query saved assessments with optional search, filters, and sorting."""
        clauses: list[str] = []
        params: list[Any] = []

        clean_search = search.strip()
        if clean_search:
            like = f"%{clean_search}%"
            clauses.append(
                "(reference_number LIKE ? OR applicant_name LIKE ? OR property_area LIKE ? OR education LIKE ?)"
            )
            params.extend([like, like, like, like])

        if prediction in ("0", "1"):
            clauses.append("prediction = ?")
            params.append(int(prediction))

        if risk in ("Low Risk", "Medium Risk", "High Risk"):
            clauses.append("risk_category = ?")
            params.append(risk)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_col = _SORT_COLUMN_MAP.get(sort_by, "created_at")
        direction = "ASC" if str(sort_dir).lower() == "asc" else "DESC"
        safe_limit = max(1, min(500, int(limit)))

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM assessments
                {where_sql}
                ORDER BY {order_col} {direction}, id DESC
                LIMIT ?;
                """,
                (*params, safe_limit),
            ).fetchall()

        return [self._hydrate_row(row) for row in rows]

    def delete_assessment(self, identifier: str | int) -> bool:
        """Delete an assessment by ID or reference number. Returns True if deleted."""
        with self._connect() as conn:
            if str(identifier).isdigit():
                cursor = conn.execute(
                    "DELETE FROM assessments WHERE id = ? OR reference_number = ?;",
                    (int(identifier), str(identifier)),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM assessments WHERE reference_number = ?;",
                    (str(identifier),),
                )
            return cursor.rowcount > 0

    def get_portfolio_analytics(self) -> dict[str, Any]:
        """Aggregate real portfolio metrics directly from saved SQLite records."""
        with self._connect() as conn:
            summary_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) AS rejected,
                    AVG(prediction_score) AS avg_score,
                    AVG(loan_amount) AS avg_loan_amount,
                    AVG(applicant_income + coapplicant_income) AS avg_total_income
                FROM assessments;
                """
            ).fetchone()

            risk_rows = conn.execute(
                """
                SELECT risk_category, COUNT(*) AS count
                FROM assessments
                GROUP BY risk_category;
                """
            ).fetchall()

            trend_rows = conn.execute(
                """
                SELECT
                    substr(created_at, 1, 10) AS day,
                    COUNT(*) AS total,
                    SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END) AS rejected
                FROM assessments
                GROUP BY substr(created_at, 1, 10)
                ORDER BY day ASC
                LIMIT 30;
                """
            ).fetchall()

            loan_rows = conn.execute(
                "SELECT loan_amount FROM assessments ORDER BY loan_amount ASC;"
            ).fetchall()

            income_rows = conn.execute(
                """
                SELECT
                    CASE
                        WHEN (applicant_income + coapplicant_income) < 3000 THEN '< 3K'
                        WHEN (applicant_income + coapplicant_income) < 6000 THEN '3K - 6K'
                        WHEN (applicant_income + coapplicant_income) < 12000 THEN '6K - 12K'
                        WHEN (applicant_income + coapplicant_income) < 30000 THEN '12K - 30K'
                        ELSE '30K+'
                    END AS bracket,
                    COUNT(*) AS total,
                    SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS approved
                FROM assessments
                GROUP BY bracket;
                """
            ).fetchall()

            area_rows = conn.execute(
                """
                SELECT
                    property_area,
                    COUNT(*) AS total,
                    SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS approved
                FROM assessments
                GROUP BY property_area
                ORDER BY total DESC;
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT id, reference_number, created_at, applicant_name, loan_amount,
                       applicant_income, coapplicant_income, prediction, result_label,
                       prediction_score, risk_category, property_area
                FROM assessments
                ORDER BY created_at DESC, id DESC
                LIMIT 6;
                """
            ).fetchall()

        total = int(summary_row["total"] or 0)
        approved = int(summary_row["approved"] or 0)
        rejected = int(summary_row["rejected"] or 0)

        risk_counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
        for row in risk_rows:
            if row["risk_category"] in risk_counts:
                risk_counts[row["risk_category"]] = int(row["count"])

        # Bucket loan amounts (in thousands) cleanly
        loan_buckets = {
            "< 100K": 0,
            "100K - 150K": 0,
            "150K - 250K": 0,
            "250K - 400K": 0,
            "400K+": 0,
        }
        for row in loan_rows:
            amt = float(row["loan_amount"] or 0)
            if amt < 100:
                loan_buckets["< 100K"] += 1
            elif amt < 150:
                loan_buckets["100K - 150K"] += 1
            elif amt < 250:
                loan_buckets["150K - 250K"] += 1
            elif amt < 400:
                loan_buckets["250K - 400K"] += 1
            else:
                loan_buckets["400K+"] += 1

        bracket_order = ["< 3K", "3K - 6K", "6K - 12K", "12K - 30K", "30K+"]
        income_map = {r["bracket"]: {"total": int(r["total"]), "approved": int(r["approved"])} for r in income_rows}
        income_distribution = [
            {
                "bracket": b,
                "total": income_map.get(b, {}).get("total", 0),
                "approved": income_map.get(b, {}).get("approved", 0),
            }
            for b in bracket_order
        ]

        return {
            "has_data": total > 0,
            "totals": {
                "total": total,
                "approved": approved,
                "rejected": rejected,
                "approval_rate": round(approved / total * 100, 1) if total > 0 else 0.0,
                "avg_score": round(float(summary_row["avg_score"] or 0.0) * 100, 1) if total > 0 else 0.0,
                "avg_loan_amount": round(float(summary_row["avg_loan_amount"] or 0.0), 1) if total > 0 else 0.0,
                "avg_total_income": round(float(summary_row["avg_total_income"] or 0.0), 0) if total > 0 else 0.0,
            },
            "risk_distribution": risk_counts,
            "trends": [
                {
                    "day": r["day"],
                    "total": int(r["total"]),
                    "approved": int(r["approved"]),
                    "rejected": int(r["rejected"]),
                }
                for r in trend_rows
            ],
            "loan_distribution": [
                {"label": k, "count": v} for k, v in loan_buckets.items()
            ],
            "income_distribution": income_distribution,
            "property_area_breakdown": [
                {
                    "area": r["property_area"],
                    "total": int(r["total"]),
                    "approved": int(r["approved"]),
                }
                for r in area_rows
            ],
            "recent_assessments": [dict(r) for r in recent_rows],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
