import os

from tavily import TavilyClient


def tavily_search_flights(query, max_results=5):
    api_key = os.getenv("Tavily_api_key") or os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("Tavily_api_key is not set")

    client = TavilyClient(api_key=api_key)
    response = client.search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
    )
    return [
        {
            "title": result.get("title", "Unknown"),
            "url": result.get("url", "Unknown"),
            "snippet": result.get("content", "Unknown"),
        }
        for result in response.get("results", [])
    ]
