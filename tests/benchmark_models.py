import os
import time

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
client = OpenAI(
    base_url=os.environ["LOCAL_LLM_BASE_URL"],
    api_key=os.environ["LOCAL_LLM_API_KEY"],
    timeout=180,
    max_retries=0,
)
models = [item.strip() for item in os.environ["LOCAL_LLM_MODELS"].split(",") if item.strip()]
prompt = "請使用繁體中文，只輸出一行：BDBU測試，17乘以23等於多少？"

for model in models:
    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort="low",
            temperature=0.0,
        )
        elapsed = time.perf_counter() - started
        content = (response.choices[0].message.content or "").replace("\n", " ")
        usage = response.usage
        print(
            f"{model}\t{elapsed:.2f}s\t"
            f"prompt={getattr(usage, 'prompt_tokens', None)}\t"
            f"completion={getattr(usage, 'completion_tokens', None)}\t"
            f"{content[:160]}"
        )
    except Exception as exc:
        print(f"{model}\tERROR\t{type(exc).__name__}: {exc}")
