from ddgs import DDGS


def search_web(query: str, max_results: int | None = None) -> list[dict]:
    results = DDGS(timeout=15).text(query, region="tw-tzh", safesearch="moderate", max_results=max_results)
    sources = []
    for item in results or []:
        url = item.get("href") or item.get("url")
        if not url:
            continue
        sources.append({
            "title": item.get("title") or url,
            "url": url,
            "snippet": item.get("body") or item.get("snippet") or "",
        })
    return sources


def sources_as_context(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{index}] 標題：{source['title']}\n網址：{source['url']}\n摘要：{source['snippet']}"
        for index, source in enumerate(sources, 1)
    )
