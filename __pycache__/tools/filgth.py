import os
from dotenv import load_dotenv
import requests

load_dotenv()

API_KEY = os.getenv("Aviation_stack_api_key")


def search_fligths(user_query: str) -> list[dict]:
    if not API_KEY:
        raise RuntimeError("Aviation_stack_api_key is not set")

    url = "https://api.aviationstack.com/v1/flights"
    params = {
        "access_key": API_KEY,
        "flight_status": "active",
        "limit": 5,
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(f"AviationStack API error: {data['error']}")
    return data.get("data", [])