import requests,os
from agents.tools.llm_operations import *
from config import WEATHER_API_KEY
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()
LANGSMITH_ENDPOINT= os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY= os.getenv("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2=os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT= os.getenv("LANGCHAIN_PROJECT")

@traceable
def get_weather(city_name: str, api_key: str = None) -> str:
    
    
    api_key = WEATHER_API_KEY
    url = (
        f"https://api.openweathermap.org/data/2.5/weather?"
        f"q={city_name}&appid={api_key}&units=metric"
    )

    try:
        response = requests.get(url,verify=False)
        data = response.json()

        # Error handling
        if response.status_code != 200:
            return f"❌ Error: {data.get('message', 'Unable to fetch weather')}"

        # Extract fields
        main = data.get("main", {})
        wind = data.get("wind", {})
        weather = data.get("weather", [{}])[0]

        temperature = main.get("temp")
        humidity = main.get("humidity")
        visibility = data.get("visibility", "N/A")
        wind_speed = wind.get("speed")
        description = weather.get("description", "").title()

        # Final formatted message
        return (
            f"🌤 **Weather Report for {city_name.title()}**\n\n"
            f"**Condition:** {description}\n"
            f"**Temperature:** {temperature}°C\n"
            f"**Humidity:** {humidity}%\n"
            f"**Wind Speed:** {wind_speed} m/s\n"
            f"**Visibility:** {visibility} meters\n"
        )

    except Exception as e:
        return f"❌ Exception occurred while fetching weather: {e}"

@traceable 
def extract_city(query: str) -> str:
    """
    Extract only the city name from user query using LLM.
    Returns a single city name without extra words.
    """
    prompt = f"""
    Extract ONLY the city name from the following user query.
    Return JUST the city name without any extra words.
    Example:
    "What is the weather in Bangalore?" -> "Bangalore"
    "Tell me temperature of New York today" -> "New York"

    Query: {query}
    """

    resp = chat_model.invoke(prompt)
    city = resp.content.strip()

    return city
