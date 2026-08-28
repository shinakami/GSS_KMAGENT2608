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


DEFAULT_BDBU_MODELS = "gemma-4-31b,gemma-4-26b-a4b,gpt-oss-20b"


def _positive_int(value: str, default: int = 3) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


if __name__ == "__main__":
    load_dotenv()
    configured_models = os.getenv("LOCAL_LLM_MODELS", DEFAULT_BDBU_MODELS)
    payload = benchmark_models(
        base_url=os.environ["LOCAL_LLM_BASE_URL"],
        api_key=os.environ["LOCAL_LLM_API_KEY"],
        models=[item.strip() for item in configured_models.split(",") if item.strip()],
        output_path=ROOT / ".bdbu_data" / "model_benchmarks.json",
        repetitions=_positive_int(os.getenv("BDBU_MODEL_BENCHMARK_REPETITIONS", "3")),
        timeout=float(os.getenv("BDBU_MODEL_BENCHMARK_TIMEOUT", "120")),
        max_output_tokens=_positive_int(
            os.getenv("BDBU_MODEL_BENCHMARK_MAX_OUTPUT_TOKENS", "2048"), 2048
        ),
    )
    print(json.dumps(payload["models"], ensure_ascii=False, indent=2))
