"""Manual benchmark entry point (not part of the pytest suite)."""

import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bdbu_agent.model_benchmark import benchmark_models


if __name__ == "__main__":
    load_dotenv()
    payload = benchmark_models(
        base_url=os.environ["LOCAL_LLM_BASE_URL"],
        api_key=os.environ["LOCAL_LLM_API_KEY"],
        models=[item.strip() for item in os.environ["LOCAL_LLM_MODELS"].split(",") if item.strip()],
        output_path=ROOT / ".bdbu_data" / "model_benchmarks.json",
    )
    print(json.dumps(payload["models"], ensure_ascii=False, indent=2))
