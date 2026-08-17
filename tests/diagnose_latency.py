import os
import time

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
client = OpenAI(
    base_url=os.environ["LOCAL_LLM_BASE_URL"],
    api_key=os.environ["LOCAL_LLM_API_KEY"],
    timeout=120,
    max_retries=0,
)

for label, extra in (("plain", {}), ("reasoning_low", {"reasoning_effort": "low"})):
    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=os.environ["LOCAL_LLM_MODEL"],
            messages=[{"role": "user", "content": "安安，請只回答：你好"}],
            temperature=0.1,
            **extra,
        )
        elapsed = time.perf_counter() - started
        content = response.choices[0].message.content or ""
        print(f"{label}: {elapsed:.2f}s, chars={len(content)}, text={content[:30]!r}")
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"{label}: ERROR after {elapsed:.2f}s: {type(exc).__name__}: {exc}")

started = time.perf_counter()
first_token = None
parts = []
stream = client.chat.completions.create(
    model=os.environ["LOCAL_LLM_MODEL"],
    messages=[{"role": "user", "content": "安安，請只回答：你好"}],
    temperature=0.1,
    reasoning_effort="low",
    stream=True,
)
for event in stream:
    text = event.choices[0].delta.content
    if text:
        if first_token is None:
            first_token = time.perf_counter() - started
        parts.append(text)
print(f"stream_reasoning_low: first_token={first_token:.2f}s, total={time.perf_counter()-started:.2f}s, chars={len(''.join(parts))}")
