"""Centralized environment-driven configuration for Smart Lender 2.0."""

from __future__ import annotations

import os
import secrets


def _parse_bool(value: str | bool | None, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _parse_float(value: str | None, default: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    try:
        parsed = float(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.environ.get("DB_PATH") or os.path.join(DATA_DIR, "smart_lender.db")

SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
DEBUG = _parse_bool(os.environ.get("FLASK_DEBUG"), default=False)

# Configurable Risk Classification Thresholds (based on estimated model approval score)
RISK_LOW_THRESHOLD = _parse_float(os.environ.get("RISK_LOW_THRESHOLD"), default=0.70)
RISK_MEDIUM_THRESHOLD = _parse_float(os.environ.get("RISK_MEDIUM_THRESHOLD"), default=0.45)
if RISK_MEDIUM_THRESHOLD >= RISK_LOW_THRESHOLD:
    RISK_MEDIUM_THRESHOLD = max(0.10, round(RISK_LOW_THRESHOLD - 0.25, 2))

# Illustrative annual interest rate assumption for repayment indicator calculation (not a bank quote)
ILLUSTRATIVE_ANNUAL_RATE_PCT = _parse_float(
    os.environ.get("ILLUSTRATIVE_ANNUAL_RATE_PCT"), default=9.5, min_val=0.0, max_val=40.0
)

APP_NAME = "Smart Lender"
APP_TAGLINE = "Smarter Lending Decisions. Explainable Risk Intelligence."
APP_VERSION = "2.0.0"
