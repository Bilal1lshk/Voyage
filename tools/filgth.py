import os

import requests


def search_fligths(user_query: str) -> list[dict]:
    api_key = os.getenv("Aviation_stack_api_key") or os.getenv("AVIATION_STACK_API_KEY")
    if not api_key:
        raise RuntimeError("Aviation_stack_api_key is not set")

    response = requests.get(
        "https://api.aviationstack.com/v1/flights",
        params={
            "access_key": api_key,
            "flight_status": "active",
            "limit": 5,
        },
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(f"AviationStack API error: {data['error']}")
    return data.get("data", [])
