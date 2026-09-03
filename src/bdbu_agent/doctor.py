"""Read-only BDBU runtime diagnostics."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

from dotenv import load_dotenv


PACKAGE_NAMES = {
    "streamlit": "streamlit",
    "openai": "openai",
    "docx": "python-docx",
    "openpyxl": "openpyxl",
    "pptx": "python-pptx",
    "pypdf": "pypdf",
    "pdfplumber": "pdfplumber",
    "playwright": "playwright",
}


def _tool(name: str, candidates: tuple[str, ...] = ()) -> dict:
    path = shutil.which(name) or next((item for item in candidates if Path(item).is_file()), None)
    return {"available": bool(path), "path": str(path or "")}


def _databases(root: Path) -> list[dict]:
    results = []
    for path in sorted((root / ".bdbu_data").glob("*.sqlite3")):
        status, error = "ok", ""
        try:
            connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=3)
            try:
                value = connection.execute("PRAGMA quick_check").fetchone()
                if not value or value[0] != "ok":
                    status = "failed"
                    error = str(value)
            finally:
                connection.close()
        except sqlite3.Error as exc:
            status, error = "failed", str(exc)
        results.append({"name": path.name, "status": status, "error": error})
    return results


def collect_health(root: Path, *, online: bool = False) -> dict:
    packages = {}
    for import_name, package_name in PACKAGE_NAMES.items():
        try:
            packages[import_name] = {"available": True, "version": metadata.version(package_name)}
        except metadata.PackageNotFoundError:
            packages[import_name] = {"available": False, "version": ""}
    tools = {
        "tesseract": _tool("tesseract", (
            "C:/Program Files/Tesseract-OCR/tesseract.exe",
            "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
        )),
        "pdftoppm": _tool("pdftoppm"),
        "libreoffice": _tool("soffice", (
            "C:/Program Files/LibreOffice/program/soffice.exe",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        )),
        "powershell": _tool("powershell.exe" if os.name == "nt" else "pwsh"),
    }
    environment = {
        "llm_base_url_configured": bool(os.getenv("LOCAL_LLM_BASE_URL", "").strip()),
        "llm_api_key_configured": bool(os.getenv("LOCAL_LLM_API_KEY", "").strip()),
        "models": [
            item.strip() for item in os.getenv("LOCAL_LLM_MODELS", os.getenv("LOCAL_LLM_MODEL", "")).split(",")
            if item.strip()
        ],
        "embedding_model_configured": bool(os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()),
        "approve_web_after_local_read": os.getenv("BDBU_APPROVE_WEB_AFTER_LOCAL_READ", "true"),
        "generated_formulas_allowed": os.getenv("BDBU_ALLOW_GENERATED_FORMULAS", "false"),
    }
    online_check = {"requested": online, "status": "not_run", "error": ""}
    if online and environment["llm_base_url_configured"] and environment["llm_api_key_configured"]:
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=os.environ["LOCAL_LLM_BASE_URL"],
                api_key=os.environ["LOCAL_LLM_API_KEY"],
                timeout=20,
                max_retries=0,
            )
            online_check.update(status="ok", models=[item.id for item in client.models.list().data])
        except Exception as exc:
            online_check.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
    databases = _databases(root)
    critical = [name for name, item in packages.items() if not item["available"]]
    if not environment["llm_base_url_configured"] or not environment["llm_api_key_configured"]:
        critical.append("model_configuration")
    if any(item["status"] != "ok" for item in databases):
        critical.append("database_integrity")
    return {
        "status": "ready" if not critical else "attention_required",
        "python": {"version": sys.version.split()[0], "supported": (3, 11) <= sys.version_info[:2] < (3, 14)},
        "packages": packages,
        "tools": tools,
        "environment": environment,
        "databases": databases,
        "online_model_service": online_check,
        "critical": critical,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the BDBU Agent runtime without changing it.")
    parser.add_argument("--online", action="store_true", help="also call the configured model list endpoint")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    result = collect_health(root, online=arguments.online)
    if arguments.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"BDBU Agent environment: {result['status']}")
        print(f"Python: {result['python']['version']} ({'supported' if result['python']['supported'] else 'unsupported'})")
        for name, item in result["tools"].items():
            print(f"{name}: {'available' if item['available'] else 'missing'} {item['path']}")
        print(f"Databases checked: {len(result['databases'])}")
        if result["critical"]:
            print("Attention: " + ", ".join(result["critical"]))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
