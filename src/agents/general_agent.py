from agents.tools.vectorstore_qdrat import *
from agents.tools.llm_operations import *
from langsmith import traceable
import os 
from dotenv import load_dotenv

load_dotenv()
LANGSMITH_ENDPOINT= os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY= os.getenv("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2=os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT= os.getenv("LANGCHAIN_PROJECT")


@traceable
def rag_answer(user_query: str, qdrant_client, embed_func):
    context = retrieve_top_chunks(
        qdrant_client=qdrant_client,
        query_text=user_query,
        embed_func=embed_func,
        collection_name="notes_docs",
        k=3
    )
    
    prompt = f"""You are a helpful assistant. Use the following context {context} to answer the question: {user_query}."""

    response = chat_model.invoke(prompt)
    return response.content
