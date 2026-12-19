import json
import logging
import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tools.filgth import search_fligths
from tools.tavily import tavily_search_flights

load_dotenv()
logger = logging.getLogger(__name__)

# Support the uppercase and mixed-case names used by existing .env files.
if not os.getenv("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = os.getenv("Groq_api_key", "")


class TravelState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    user_query: str
    flight_result: str
    hotel_result: str
    itinerary: str
    llm_calls: Annotated[int, operator.add]


class TripRequest(BaseModel):
    query: str = Field(min_length=3)
    user_id: str = "user"
    trip_id: str = "trip"


class TripResponse(BaseModel):
    itinerary: str
    flight_result: str
    hotel_result: str
    llm_calls: int


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    max_tokens=1500,
    timeout=60,
    max_retries=2,
)


def flights_agent(state: TravelState):
    result = search_fligths(state["user_query"])
    formatted_flights = [
        {
            "airline": flight.get("airline", {}).get("name"),
            "flight": flight.get("flight", {}).get("iata") or flight.get("flight", {}).get("number"),
            "departure": flight.get("departure", {}).get("airport"),
            "arrival": flight.get("arrival", {}).get("airport"),
            "status": flight.get("flight_status"),
        }
        for flight in result
    ]
    return {
        "flight_result": json.dumps(formatted_flights, ensure_ascii=False),
        "messages": [
            HumanMessage(content=state["user_query"]),
            AIMessage(content=f"Flight results:\n{json.dumps(formatted_flights, ensure_ascii=False)}"),
        ],
    }


def hotels_agent(state: TravelState):
    result = tavily_search_flights(f"hotels {state['user_query']}")
    return {
        "hotel_result": json.dumps(result, ensure_ascii=False),
        "messages": [AIMessage(content=f"Hotel results:\n{result}")],
    }



def itinerary_agent(state: TravelState):
    prompt = f"""
You are a factual travel planning assistant.

USER REQUEST:
{state["user_query"]}

VERIFIED FLIGHT DATA:
{state["flight_result"]}

VERIFIED HOTEL DATA:
{state["hotel_result"]}

STRICT RULES:

1. Never invent flight routes, airlines, flight numbers,
   departure times, arrival times or prices.

2. Never assume an airline operates a route.

3. Only mention flights if the supplied flight data
   explicitly confirms the requested departure and
   destination airports.

4. If flight data is empty, irrelevant or does not
   match the requested route, clearly state:
   "No verified matching flight information is available."

5. Never invent hotel names, prices, availability
   or booking confirmations.

6. Do not suggest international day trips or
   destinations unless explicitly requested.

7. Do not assume that nearby cities are accessible
   by flight.

8. Separate verified information from general
   travel recommendations.

9. Never claim that a booking has been made.

OUTPUT FORMAT:

Trip Overview

Summarize the user's requested destination and dates.
Only include details actually provided.

Day-by-Day Itinerary

Create practical daily activities based on the requested destination.
Do not invent transportation or booking details.

Flight Information

Show only verified matching flight information.
Otherwise clearly state that it is unavailable.

Hotel Information

Show only verified hotel information.
Otherwise clearly state that it is unavailable.

Important Notes

Identify missing information and anything the traveler needs to confirm.

Use plain text only.
Do not use Markdown.
Do not use bold markers.
Do not use tables.
Do not use hash headings.
Do not use bullet symbols.
If you need a list, write numbered items on separate lines.
"""

    response = llm.invoke([
        SystemMessage(
            content=(
                "You are a factual travel planner. "
                "Never fabricate travel information. "
                "Missing data must remain missing."
            )
        ),
        HumanMessage(content=prompt),
    ])

    itinerary = str(response.content).strip()
    lines = []
    for line in itinerary.splitlines():
        cleaned = line.strip()
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        if cleaned.startswith("#"):
            cleaned = cleaned.lstrip("#").strip()
        if cleaned.startswith(("- ", "* ", "+ ")):
            cleaned = cleaned[2:].strip()
        if "|" in cleaned:
            continue
        lines.append(cleaned)
    itinerary = "\n".join(lines).strip()

    return {
        "itinerary": itinerary,
        "messages": [AIMessage(content=itinerary)],
        "llm_calls": 1,
    }


def finalize_agent(state: TravelState):
    prompt = f"""    Write a short final summary of this travel plan.
    Do not wrap the response in a code fence.
    Use 2-3 clear paragraphs or concise bullets and omit raw data.

User query: {state["user_query"]}
Flights: {state["flight_result"]}
Hotels: {state["hotel_result"]}
Itinerary: {state["itinerary"]}"""
    response = llm.invoke([
        SystemMessage(content="You are a travel agent. Reply in plain text only. Never use markdown: no **, no |, no # headings, no tables."),
        HumanMessage(content=prompt),
    ])
    return {
        "messages": [AIMessage(content=response.content)],
        "llm_calls": 1,
    }


builder = StateGraph(TravelState)
builder.add_node("flights", flights_agent)
builder.add_node("hotels", hotels_agent)
builder.add_node("itinerary", itinerary_agent)
builder.add_node("finalize", finalize_agent)
builder.add_edge(START, "flights")
builder.add_edge("flights", "hotels")
builder.add_edge("hotels", "itinerary")
builder.add_edge("itinerary", "finalize")
builder.add_edge("finalize", END)

graph = builder.compile(checkpointer=MemorySaver())


def run_trip(user_id: str, trip_id: str, query: str):
    config = {
        "configurable": {
            "thread_id": f"{user_id}:{trip_id}",
            "user_id": user_id,
        }
    }
    return graph.invoke(
        {"user_query": query, "messages": [], "llm_calls": 0},
        config=config,
    )


app = FastAPI(title="AI Trip Planner API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://voyagefrontend.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/trips", response_model=TripResponse)
def create_trip(request: TripRequest):
    try:
        result = run_trip(request.user_id, request.trip_id, request.query)
        return TripResponse(
            itinerary=result.get("itinerary", ""),
            flight_result=result.get("flight_result", ""),
            hotel_result=result.get("hotel_result", ""),
            llm_calls=result.get("llm_calls", 0),
        )
    except Exception as exc:
        logger.exception("Trip planning request failed")
        raise HTTPException(
            status_code=500,
            detail="Trip planning failed. Check backend logs for details.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
