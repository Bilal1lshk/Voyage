import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()
client = TavilyClient(api_key=os.getenv("Tavily_api_key"))

def tavily_search_flights(query, max_results=5):
    response = client.search(
        query=f"flights {query}",
        max_results=max_results,
        search_depth="advanced",
    )

    flights = []
    for result in response.get("results", []):
        flights.append({
            "title": result.get("title", "Unknown"),
            "url": result.get("url", "Unknown"),
            "snippet": result.get("content", "Unknown"),
        })
    return flights
