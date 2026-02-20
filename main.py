"""
LangChain + GROQ Weather Q&A API
=================================
A FastAPI app that:
1. Accepts user questions about weather/travel/activities
2. Fetches live weather data from Open-Meteo (free, no API key needed)
3. Passes that data into a LangChain chain powered by GROQ's Llama 3.1 8B Instant
4. Returns a rich, LLM-generated answer
"""

import os
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# App & LLM Initialization
# ──────────────────────────────────────────────

app = FastAPI(
    title="LangChain + GROQ Weather Q&A",
    description="Ask questions and get AI answers enriched with live weather data.",
    version="1.0.0",
)

# Initialize the GROQ LLM via LangChain
llm = ChatGroq(
    api_key=os.environ.get("GROQ_API_KEY"),   # Set this in your environment
    model="llama-3.1-8b-instant",
    # api_key=os.environ.get("GROQ_API_KEY"),   # Set this in your environment
    temperature=0.7,
    max_tokens=1024
)

# ──────────────────────────────────────────────
# Request / Response Models
# ──────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    city: str = "London"          # Default city for weather context
    latitude: float = 51.5074    # Default: London
    longitude: float = -0.1278

class AnswerResponse(BaseModel):
    question: str
    city: str
    weather_summary: str
    answer: str

# ──────────────────────────────────────────────
# External API Helper — Open-Meteo (Free, no key)
# ──────────────────────────────────────────────

async def fetch_weather(latitude: float, longitude: float) -> dict:
    """
    Fetches current weather from Open-Meteo API.
    Returns a dict with temperature, wind speed, and weather code.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,wind_speed_10m,weather_code,relative_humidity_2m",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "forecast_days": 1,
    }
    async with httpx.AsyncClient() as client:
        response = await client.get(url, params=params, timeout=10.0)
        response.raise_for_status()
        return response.json()

def parse_weather_code(code: int) -> str:
    """Convert WMO weather code to a human-readable description."""
    code_map = {
        0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
        45: "foggy", 48: "icy fog", 51: "light drizzle", 53: "moderate drizzle",
        61: "slight rain", 63: "moderate rain", 65: "heavy rain",
        71: "slight snow", 73: "moderate snow", 75: "heavy snow",
        80: "slight showers", 81: "moderate showers", 82: "violent showers",
        95: "thunderstorm", 96: "thunderstorm with hail", 99: "heavy thunderstorm with hail",
    }
    return code_map.get(code, f"weather code {code}")

def format_weather_summary(data: dict) -> str:
    """Format raw API response into a readable weather summary string."""
    current = data.get("current", {})
    temp = current.get("temperature_2m", "N/A")
    wind = current.get("wind_speed_10m", "N/A")
    humidity = current.get("relative_humidity_2m", "N/A")
    condition = parse_weather_code(current.get("weather_code", 0))
    return (
        f"Condition: {condition}, Temperature: {temp}°C, "
        f"Wind: {wind} km/h, Humidity: {humidity}%"
    )

# ──────────────────────────────────────────────
# LangChain Chain Definition
# ──────────────────────────────────────────────

# Prompt template that injects weather context into the LLM call
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant with access to real-time weather data.
Use the provided weather information to give accurate, practical, and friendly answers.
Always reference the weather data in your response when relevant.
Keep answers concise (2-4 sentences) but genuinely useful."""
    ),
    (
        "human",
        """Current weather in {city}:
{weather_summary}

User question: {question}

Please answer the question using the weather context above."""
    ),
])

# Chain: prompt → LLM → parse output as string
qa_chain = prompt | llm | StrOutputParser()

# ──────────────────────────────────────────────
# API Routes
# ──────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "message": "LangChain + GROQ Weather Q&A API",
        "usage": "POST /ask with { question, city, latitude, longitude }",
        "example_cities": {
            "London":   {"latitude": 51.5074, "longitude": -0.1278},
            "New York":  {"latitude": 40.7128, "longitude": -74.0060},
            "Tokyo":     {"latitude": 35.6762, "longitude": 139.6503},
            "Karachi":   {"latitude": 24.8607, "longitude": 67.0011},
        }
    }


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Main endpoint: fetches weather → builds LangChain prompt → returns LLM answer.
    
    Flow:
      1. Validate input
      2. Fetch live weather from Open-Meteo API
      3. Format weather as readable summary
      4. Run LangChain chain (prompt + GROQ Llama 3.1 8B Instant)
      5. Return structured response
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1: Fetch external API data
    try:
        weather_data = await fetch_weather(request.latitude, request.longitude)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Weather API error: {str(e)}")

    # Step 2: Format weather for the prompt
    weather_summary = format_weather_summary(weather_data)

    # Step 3: Run LangChain chain
    try:
        answer = await qa_chain.ainvoke({
            "city": request.city,
            "weather_summary": weather_summary,
            "question": request.question,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return AnswerResponse(
        question=request.question,
        city=request.city,
        weather_summary=weather_summary,
        answer=answer,
    )


@app.post("/compare")
async def compare_cities(city_a: str, lat_a: float, lon_a: float,
                          city_b: str, lat_b: float, lon_b: float,
                          question: str = "Which city is better to visit today?"):
    """
    Bonus endpoint: fetches weather for TWO cities and asks the LLM to compare them.
    Demonstrates chaining multiple external API calls before a single LLM call.
    """
    try:
        weather_a, weather_b = await fetch_weather(lat_a, lon_a), await fetch_weather(lat_b, lon_b)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Weather API error: {str(e)}")

    summary_a = format_weather_summary(weather_a)
    summary_b = format_weather_summary(weather_b)

    compare_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a travel advisor. Compare weather in two cities and give a recommendation."),
        ("human", (
            f"City A — {city_a}: {summary_a}\n"
            f"City B — {city_b}: {summary_b}\n\n"
            f"Question: {question}\n"
            "Give a 3-sentence recommendation."
        )),
    ])

    chain = compare_prompt | llm | StrOutputParser()
    answer = await chain.ainvoke({})

    return {
        "city_a": {"name": city_a, "weather": summary_a},
        "city_b": {"name": city_b, "weather": summary_b},
        "question": question,
        "recommendation": answer,
    }