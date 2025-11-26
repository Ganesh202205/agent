# Retrieval-Augmented Generation (RaG) Application

## Overview
This project implements a Retrieval-Augmented Generation (RaG) pipeline using Azure OpenAI, Qdrant Vector Database, and LangSmith for tracing and debugging. The application processes PDF documents, generates embeddings, stores them in a vector database, and provides a chat-like interface for querying the document content.

---

## Features
- **PDF Processing**: Extracts text from PDF files and splits it into manageable chunks.
- **Embeddings Generation**: Converts text chunks into embeddings using Azure OpenAI.
- **Vector Database**: Stores embeddings in Qdrant for efficient similarity search.
- **Query Handling**: Retrieves relevant chunks from Qdrant and generates responses using Azure OpenAI.
- **Tracing**: Integrates LangSmith for tracing and debugging the RaG pipeline.
- **Streamlit UI**: Provides a user-friendly chat interface for querying document content.

---

## Project Structure
```
rag_agent/
├── src/
│   ├── config.py                # Configuration file for API keys and settings
│   ├── main.py                  # Entry point for the application
│   ├── agents/
│   │   ├── general_agent.py     # Implements the RaG pipeline
│   │   └── tools/
│   │       ├── llm_operations.py  # Functions for LLM interactions
│   │       ├── vectorstore_qdrat.py # Functions for Qdrant operations
│   │       ├── weather_api.py      # Example API integration
│   └── __pycache__/             # Compiled Python files
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .env                         # Environment variables
```

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <repository-url>
cd rag_agent
```

### 2. Create a Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add the following:
```
AZURE_OPENAI_API_KEY=<your-azure-api-key>
AZURE_OPENAI_ENDPOINT=<your-azure-endpoint>
AZURE_API_VERSION=<api-version>
QDRANT_URL=<qdrant-url>
QDRANT_API_KEY=<qdrant-api-key>
LANGSMITH_API_KEY=<langsmith-api-key>
LANGSMITH_PROJECT_NAME=RaG Application
```

### 5. Run the Application
```bash
python src/main.py
```

---

## Usage
1. **PDF Processing**:
   - Upload a PDF file to the application.
   - The application extracts text, splits it into chunks, and generates embeddings.

2. **Querying**:
   - Use the chat interface to ask questions about the document.
   - The application retrieves relevant chunks and generates a response.

3. **Tracing**:
   - View traces in the LangSmith dashboard for debugging and monitoring.

---

## Key Components

### 1. **`general_agent.py`**
- Implements the `rag_answer` function, which:
  - Retrieves relevant chunks from Qdrant.
  - Constructs a prompt using the retrieved context.
  - Invokes the Azure OpenAI model to generate a response.

### 2. **`vectorstore_qdrat.py`**
- Handles operations related to the Qdrant vector database, such as:
  - Storing embeddings.
  - Performing similarity searches.

### 3. **`llm_operations.py`**
- Contains functions for interacting with the Azure OpenAI API, such as:
  - Generating embeddings.
  - Invoking the language model.

### 4. **`weather_api.py`**
- Demonstrates integration with an external API (e.g., weather data).

---

## Dependencies
- **Python 3.11**
- **Azure OpenAI**
- **Qdrant**
- **LangSmith**
- **Streamlit**
- **PyPDF2**

---

## Troubleshooting
- **LangSmith Tracing Not Visible**:
  - Ensure the `LANGSMITH_API_KEY` is set correctly in the `.env` file.
  - Verify that the LangSmith library is up-to-date.

- **Qdrant Connection Issues**:
  - Check the `QDRANT_URL` and `QDRANT_API_KEY` in the `.env` file.
  - Ensure the Qdrant server is running.

- **Azure OpenAI Errors**:
  - Verify the `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT`.
  - Ensure the API version is correct.

---

## Future Enhancements
- Add support for multiple document uploads.
- Implement caching for frequently asked queries.
- Enhance the UI with additional features (e.g., file upload).

---

## License
This project is licensed under the MIT License. See the LICENSE file for details.

---

## Acknowledgments
- [Azure OpenAI](https://azure.microsoft.com/en-us/services/openai/)
- [Qdrant](https://qdrant.tech/)
- [LangSmith](https://langsmith.com/)
- [Streamlit](https://streamlit.io/)
