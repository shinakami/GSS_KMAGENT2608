import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bdbu_agent.model_keepalive import start_keepalive


load_dotenv()
state = start_keepalive(
    os.environ["LOCAL_LLM_BASE_URL"],
    os.environ["LOCAL_LLM_API_KEY"],
    os.environ["LOCAL_LLM_MODEL"],
    interval_seconds=240,
)
deadline = time.time() + 150
while state["status"] == "warming" and time.time() < deadline:
    time.sleep(0.2)
print(f"status={state['status']}, latency={state['last_latency']}, error={state['last_error']}")
if state["status"] != "ready":
    raise SystemExit(1)
