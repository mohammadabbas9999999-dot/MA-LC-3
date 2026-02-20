# LangChain + GROQ Weather Q&A API

A practical learning project that demonstrates core LangChain patterns using the **GROQ API** and **Llama 3.1 8B Instant** model, integrated with a real external API (Open-Meteo weather).

---

## What You'll Learn

| Concept | Where It Appears |
|---|---|
| LangChain `ChatPromptTemplate` | `prompt` in `main.py` |
| LCEL chain composition (`|` operator) | `qa_chain = prompt \| llm \| StrOutputParser()` |
| `ChatGroq` LLM initialization | Top of `main.py` |
| External API call inside a route | `fetch_weather()` function |
| Async FastAPI route handlers | `/ask` and `/compare` endpoints |
| Multi-step chaining | `/compare` — two API calls → one LLM call |

---

## Project Structure

```
langchain-groq-project/
├── main.py             # All app logic (routes + chain)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md           # This file
```

---

## Setup

### 1. Get a Free GROQ API Key
Visit [https://console.groq.com](https://console.groq.com) → sign up → create an API key (free tier is generous).

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Your API Key
```bash
# Option A: export directly
export GROQ_API_KEY=your_key_here

# Option B: create a .env file
cp .env.example .env
# then edit .env with your key

# If using .env, add this to the top of main.py:
# from dotenv import load_dotenv; load_dotenv()
```

### 4. Run the Server
```bash
uvicorn main:app --reload
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API Endpoints

### `GET /`
Returns available endpoints and example city coordinates.

---

### `POST /ask`
Ask a question enriched with live weather data.

**Request body:**
```json
{
  "question": "Should I go cycling today?",
  "city": "Tokyo",
  "latitude": 35.6762,
  "longitude": 139.6503
}
```

**Response:**
```json
{
  "question": "Should I go cycling today?",
  "city": "Tokyo",
  "weather_summary": "Condition: partly cloudy, Temperature: 22°C, Wind: 14 km/h, Humidity: 68%",
  "answer": "With partly cloudy skies and a mild 22°C in Tokyo, cycling conditions are quite good today! The 14 km/h winds are light enough to be manageable, and the humidity at 68% won't make it too uncomfortable. Go for it — just pack a light layer in case the clouds bring a brief shower."
}
```

---

### `POST /compare`
Compare weather between two cities and get a travel recommendation.

**Query params:**
```
city_a=London&lat_a=51.5074&lon_a=-0.1278
city_b=Barcelona&lat_b=41.3851&lon_b=2.1734
question=Which city should I fly to this weekend?
```

**Response:**
```json
{
  "city_a": {"name": "London", "weather": "Condition: overcast, Temperature: 12°C, Wind: 22 km/h, Humidity: 85%"},
  "city_b": {"name": "Barcelona", "weather": "Condition: clear sky, Temperature: 24°C, Wind: 11 km/h, Humidity: 55%"},
  "question": "Which city should I fly to this weekend?",
  "recommendation": "Barcelona is the clear winner this weekend — clear skies, 24°C, and low humidity make it perfect for exploring outdoors. London's overcast skies and 85% humidity will make any outdoor plans feel grey and damp. Book that Barcelona flight!"
}
```

---

## How the LangChain Chain Works

```
User Request
     │
     ▼
fetch_weather()          ← External API (Open-Meteo, no key needed)
     │
     ▼
format_weather_summary() ← Converts raw JSON → readable string
     │
     ▼
ChatPromptTemplate       ← Injects city + weather + question into prompt
     │
     ▼
ChatGroq (Llama 3.1 8B)  ← GROQ inference, extremely fast
     │
     ▼
StrOutputParser()        ← Extracts plain text from LLM message
     │
     ▼
JSON Response to User
```

The chain is built using **LCEL** (LangChain Expression Language):
```python
qa_chain = prompt | llm | StrOutputParser()
```
Each `|` passes the output of one component as input to the next — clean, composable, and easy to extend.

---

## Extending the Project

Ideas for taking this further:

- **Add memory**: Use `ConversationBufferMemory` so users can have multi-turn conversations
- **Add more APIs**: Pull in news headlines or air quality data alongside weather
- **Add a retriever**: Store weather history in a vector store and use RAG for trend questions
- **Add streaming**: Use `chain.astream()` and FastAPI's `StreamingResponse` for real-time token output
- **Add agents**: Replace the chain with a LangChain agent that decides which APIs to call

---

## Quick curl Test

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What should I wear outside today?",
    "city": "New York",
    "latitude": 40.7128,
    "longitude": -74.0060
  }'
```
