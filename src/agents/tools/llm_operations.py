from langchain_openai import AzureChatOpenAI
from openai import AzureOpenAI
from config import * 
from typing import List
import time,math
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from dotenv import load_dotenv

load_dotenv()

LANGSMITH_ENDPOINT= os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY= os.getenv("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2=os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT= os.getenv("LANGCHAIN_PROJECT")



chat_model = (AzureChatOpenAI(
    azure_deployment=AZURE_OPENAI_MODEL,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_API_VERSION,
    temperature=0.1,
    max_completion_tokens=15000    
))

client =  wrap_openai(AzureOpenAI(
    api_version=AZURE_API_VERSION,
    api_key=AZURE_OPENAI_API_KEY   
))

@traceable
def generate_embeddings(texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(
        input=texts,
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        #azure_endpoint=AZURE_OPENAI_ENDPOINT
    )
    return [item.embedding for item in response.data]

def generate_llm_response(text:str)->str:
    response = chat_model.invoke(text)
    return str(response.content)

def embed_chunks(chunks, batch_size=50):
    all_embeddings = []

    total_batches = math.ceil(len(chunks) / batch_size)
    print(f"Total chunks: {len(chunks)}, Batches: {total_batches}")

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        print(f"Creating embeddings for batch {i//batch_size + 1}/{total_batches}")

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
        )

        # Extract embeddings
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

        # Sleep to avoid rate limit
        time.sleep(1.5)

    return all_embeddings