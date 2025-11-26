import streamlit as st
import time
from agents.tools.vectorstore_qdrat import store_in_memory_qdrant
from agents.general_agent import rag_answer
from agents.tools.llm_operations import *
from agents.tools.utils import load_pickle
from agents.tools.weather_api import *
from langsmith import traceable
from config import *
from dotenv import load_dotenv

load_dotenv()
LANGSMITH_ENDPOINT= os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY= os.getenv("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2=os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT= os.getenv("LANGCHAIN_PROJECT")



@traceable
def classify_intent(query: str) -> str:
    """
    LLM decides whether query is WEATHER or RAG.
    """
    prompt = f"""
    Classify the user query into one category:
    - weather: if the user is asking about temperature, weather, climate, rain, humidity, etc.
    - rag:     if the user is asking about documents, notes, or any general knowledge.
    
    Return ONLY one word: "weather" or "rag".
    
    Query: {query}
    """

    resp = chat_model.invoke(prompt)
    response=resp.content.strip().lower()

    # Safety fallback
    if "weather" in response:
        return "weather"
    else:
        return "rag"

@traceable(name="User Query Handler")
def handle_query(user_query):
    intent = classify_intent(user_query)

    if intent == "weather":
        city = extract_city(user_query)
        return get_weather(city)
    else:
        return rag_answer(
            user_query=user_query,
            qdrant_client=qdrant_client,
            embed_func=generate_embeddings
        )


st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot (PDF + Qdrant + Pickle)")


if "vectors_loaded" not in st.session_state:


    chunks, embeddings = load_pickle("stored_vectors.pkl")
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings
    st.session_state.vectors_loaded = True
else:
    chunks = st.session_state.chunks
    embeddings = st.session_state.embeddings

dim = len(embeddings[0])


if "qdrant_initialized" not in st.session_state:
    
    qdrant_client = store_in_memory_qdrant(
        embeddings=embeddings,
        chunks=chunks,
        dim=dim
    )

    st.session_state.qdrant_client = qdrant_client
    st.session_state.qdrant_initialized = True

else:
    qdrant_client = st.session_state.qdrant_client
    

if "messages" not in st.session_state:
    st.session_state.messages = []

chat_container = st.container()
with chat_container:
    # Display conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# ------------------------------------------------------
# Input box
# ------------------------------------------------------
user_query = st.chat_input("Type your question...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})

    with chat_container:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                time.sleep(1)
                intent = classify_intent(user_query)
                if intent == "weather":
                    city = extract_city(user_query)
                    answer = get_weather(city)
                else:
                    answer = rag_answer(
                        user_query=user_query,
                        qdrant_client=qdrant_client,
                        embed_func=generate_embeddings
                    )
                st.write(answer)
            

    st.session_state.messages.append({"role": "assistant", "content": answer})
