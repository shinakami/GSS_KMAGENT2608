"""Persistent, content-addressed cache for attachment and Word preprocessing."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .document_ir import template_id as calculate_template_id
from .document_loader import extract_text_from_bytes
from .office_toolchain import (
    extract_docx_position_map,
    extract_docx_section_map,
    preflight_docx_template,
)
from .sqlite_utils import sqlite_connection


# Template compilation now includes deterministic known-font substitution.
# Keeping the old cache version would resurrect binaries compiled before the
# font pass and make DOCX/PDF rendering differ across hosts.
CACHE_VERSION = "preprocess-v3-font-fallback"


def _database() -> Path:
    configured = os.getenv("BDBU_PREPROCESSING_CACHE_DB", "").strip()
    return Path(configured or Path(__file__).resolve().parents[2] / ".bdbu_data" / "preprocessing_cache.sqlite3")


def _identity(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _initialize(connection) -> None:
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS attachment_text_cache(
               content_sha256 TEXT NOT NULL, suffix TEXT NOT NULL, version TEXT NOT NULL,
               extracted_text TEXT NOT NULL, last_accessed TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
               PRIMARY KEY(content_sha256,suffix,version))"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS docx_template_cache(
               content_sha256 TEXT NOT NULL, version TEXT NOT NULL,
               compiled_data BLOB NOT NULL, template_id TEXT NOT NULL,
               preflight_json TEXT NOT NULL, sections_json TEXT NOT NULL,
               position_map_json TEXT NOT NULL,
               last_accessed TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
               PRIMARY KEY(content_sha256,version))"""
    )


def extract_text_cached(name: str, data: bytes, *, extractor=None) -> tuple[str, bool]:
    identity = _identity(data)
    suffix = Path(name).suffix.casefold()
    database = _database()
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite_connection(database, timeout=20) as connection:
        _initialize(connection)
        row = connection.execute(
            "SELECT extracted_text FROM attachment_text_cache "
            "WHERE content_sha256=? AND suffix=? AND version=?",
            (identity, suffix, CACHE_VERSION),
        ).fetchone()
        if row is not None:
            connection.execute(
                "UPDATE attachment_text_cache SET last_accessed=CURRENT_TIMESTAMP "
                "WHERE content_sha256=? AND suffix=? AND version=?",
                (identity, suffix, CACHE_VERSION),
            )
            return str(row[0]), True
    extracted = (extractor or extract_text_from_bytes)(name, data)
    with sqlite_connection(database, timeout=20) as connection:
        _initialize(connection)
        connection.execute(
            "INSERT OR REPLACE INTO attachment_text_cache VALUES(?,?,?,?,CURRENT_TIMESTAMP)",
            (identity, suffix, CACHE_VERSION, extracted),
        )
    return extracted, False


def compile_docx_cached(name: str, data: bytes) -> tuple[dict, bool]:
    identity = _identity(data)
    database = _database()
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite_connection(database, timeout=20) as connection:
        _initialize(connection)
        row = connection.execute(
            "SELECT compiled_data,template_id,preflight_json,sections_json,position_map_json "
            "FROM docx_template_cache WHERE content_sha256=? AND version=?",
            (identity, CACHE_VERSION),
        ).fetchone()
        if row is not None:
            connection.execute(
                "UPDATE docx_template_cache SET last_accessed=CURRENT_TIMESTAMP "
                "WHERE content_sha256=? AND version=?",
                (identity, CACHE_VERSION),
            )
            return {
                "compiled_data": bytes(row[0]),
                "template_id": str(row[1]),
                "preflight": json.loads(row[2]),
                "sections": json.loads(row[3]),
                "position_map": json.loads(row[4]),
            }, True
    preflight = preflight_docx_template(data, name)
    compiled_data = preflight.pop("compiled_data", data)
    result = {
        "compiled_data": compiled_data,
        "template_id": calculate_template_id(compiled_data),
        "preflight": preflight,
        "sections": extract_docx_section_map(compiled_data),
        "position_map": extract_docx_position_map(compiled_data),
    }
    with sqlite_connection(database, timeout=20) as connection:
        _initialize(connection)
        connection.execute(
            "INSERT OR REPLACE INTO docx_template_cache VALUES(?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
            (
                identity, CACHE_VERSION, compiled_data, result["template_id"],
                json.dumps(preflight, ensure_ascii=False),
                json.dumps(result["sections"], ensure_ascii=False),
                json.dumps(result["position_map"], ensure_ascii=False),
            ),
        )
    return result, False
