"""Small repeatable Traditional-Chinese retrieval benchmark.

Run with: ``python tests/benchmark_retrieval.py``
It creates an isolated temporary index and never reads private knowledge files.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bdbu_agent.knowledge_index import KnowledgeIndex


FIXTURE = Path(__file__).parent / "fixtures" / "retrieval_cases.json"
DOCUMENTS = {
    "security.txt": "系統安全設計包含身分驗證、角色權限、資料加密與稽核紀錄。",
    "inventory.txt": "藥品供應監測包含庫存預警、採購通知與缺藥供應風險。",
    "database.txt": "資料庫規格包含備份排程、還原演練與異地復原。",
    "api.txt": "API 介接規格包含 OAuth 授權、錯誤碼與超時重試。",
}


def run(mode: str, cases: list[dict]) -> dict:
    with tempfile.TemporaryDirectory(prefix="bdbu-retrieval-") as temporary:
        root = Path(temporary)
        folder = root / "knowledge"
        folder.mkdir()
        for name, text in DOCUMENTS.items():
            (folder / name).write_text(text, encoding="utf-8")
        index = KnowledgeIndex(root / "index.sqlite3", llamaindex_mode=mode)
        index.refresh(folder)
        hits, elapsed = 0, []
        for case in cases:
            started = time.perf_counter()
            results = index.search_many([case["query"]], top_k=3)
            elapsed.append((time.perf_counter() - started) * 1000)
            hits += bool(results and results[0]["source"] == case["source"])
        return {
            "mode": mode,
            "hit_at_1": round(hits / max(1, len(cases)), 4),
            "mean_ms": round(sum(elapsed) / max(1, len(elapsed)), 2),
            "cases": len(cases),
        }


if __name__ == "__main__":
    benchmark_cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    print(json.dumps([run("off", benchmark_cases), run("hybrid", benchmark_cases)], ensure_ascii=False, indent=2))
