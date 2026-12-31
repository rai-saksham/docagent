"""Web search: Tavily if a key is set, otherwise ddgs."""

import os


def search_web(query: str, max_results: int = 5) -> list[dict]:
    n = max(1, min(max_results, 5))
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient

        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        rows = client.search(query, max_results=n, timeout=12)["results"]
        return [{"title": r["title"], "url": r["url"], "snippet": r["content"][:500]} for r in rows]
    from ddgs import DDGS

    rows = DDGS(timeout=12).text(query, max_results=n)
    return [{"title": r["title"], "url": r["href"], "snippet": r["body"][:500]} for r in rows]
