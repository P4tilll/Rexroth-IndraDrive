# Product Requirements Document (PRD)
# Bosch Rexroth Troubleshooting Guide – RAG Application

**Version:** 1.0  
**Application Type:** Retrieval-Augmented Generation (RAG)  
**Backend:** Python + LangChain  
**Frontend:** Streamlit  
**LLM Provider:** Groq  
**LLM Model:** GPT-OSS 120B  
**Embedding Model:** all-MiniLM-L6-v2  

---

## 1. Product Overview

Build a simple, interactive Retrieval-Augmented Generation (RAG) application that allows users to ask natural-language questions about the Bosch Rexroth troubleshooting guide (provided as a PDF document).

The application should retrieve relevant information from the PDF and generate accurate, context-grounded responses using an LLM.

The application must incorporate the following capabilities:

1. LLM-based query classification.
2. Query expansion with three alternative query formulations.
3. Intelligent retrieval routing based on query classification.
4. Cross-encoder reranking for broad queries.
5. Semantic caching for frequently asked questions.
6. Source chunk visibility and retrieval transparency.
7. Real-time visualization of routing decisions, latency and cache activity.

The application is intended to demonstrate an end-to-end, practical RAG architecture with multiple retrieval strategies.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Python Interpreter | Python 3.12 |
| Backend Framework | LangChain |
| Frontend | Streamlit |
| LLM Provider | Groq |
| LLM Model | GPT-OSS 120B |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Document Format | PDF |
| PDF Processing | PyPDF |
| Text Chunking | RecursiveCharacterTextSplitter |
| Vector Database | FAISS (local) |
| Reranker | Cross-Encoder |
| Semantic Cache | Local persistent semantic cache |
| Configuration | Python dotenv |

### Important implementation constraints

- Use GPT-OSS 120B through the Groq API for all LLM-based operations.
- The same model must be used for classification, query expansion and final response generation.
- API credentials are already configured in the `.env` file in the working directory.
- Never hardcode API keys or expose credentials in the application.
- Reuse existing environment variables. Do not overwrite the existing `.env` file.
- Use all-MiniLM-L6-v2 for local CPU-based embedding generation.
- Avoid unnecessary architectural complexity.
- All packages must be installed inside the project's virtual environment.

## 3. Environment Setup

Before implementing the application:

1. Inspect the current working directory.
2. Create a Python virtual environment named `.venv`.
3. Use the Python 3.12 interpreter.
4. Activate the virtual environment.
5. Install all required dependencies inside the virtual environment.
6. Generate a `requirements.txt` file containing the dependencies.
7. Ensure all execution instructions use the virtual environment.

Example setup commands for Windows:

```powershell
py -3.12 -m venv .venv

.venv\Scripts\activate

python -m pip install --upgrade pip
```

The application must load environment variables using `python-dotenv`.

Example:

```python
from dotenv import load_dotenv
import os

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
```

Validate that the required Groq API key is available before initializing the LLM.

Do not print API keys in logs or the Streamlit interface.

## 4. Document Ingestion Pipeline

The application must ingest the Bosch Rexroth troubleshooting guide PDF.

### 4.1 PDF Loading

- Load the PDF using LangChain's PDF document loader.
- Extract text from all pages.
- Preserve page-level metadata wherever possible.
- Each document chunk must retain its original page number and source filename.

### 4.2 Text Chunking

Use LangChain's `RecursiveCharacterTextSplitter`.

Configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 1024 |
| Chunk Overlap | 64 |
| Separator Strategy | Recursive Character Splitting |

Preserve document metadata when generating chunks.

### 4.3 Embedding Generation

Use:

`sentence-transformers/all-MiniLM-L6-v2`

Requirements:

- Run embeddings locally on the CPU.
- Do not use Groq or another cloud service for embedding generation.
- Generate embeddings for all document chunks.
- Ensure query embeddings use the same embedding model.

### 4.4 Vector Database

Use FAISS as the local vector store.

Requirements:

- Store document embeddings in a local FAISS index.
- Support similarity-based retrieval.
- Persist the index locally.
- Avoid rebuilding the index on every application launch.
- Provide a mechanism to rebuild the index if the source PDF changes.

## 5. Query Processing and Routing Architecture

The application must implement an intelligent query-processing pipeline.

The high-level workflow is:

```mermaid
flowchart TD
    A["User submits question"] --> B["LLM Query Classifier"]
    B --> C{"Query Classification"}
    C -->|"Irrelevant"| D["Return Irrelevant Query Message"]
    C -->|"Factual"| E["Semantic Cache Lookup"]
    C -->|"Broad"| E
    E --> F{"Cache Hit?"}
    F -->|"Yes"| G["Return Cached Response"]
    F -->|"No"| H["Query Expansion"]
    H --> I{"Query Type"}
    I -->|"Factual"| J["Retrieve Top 2 Chunks"]
    I -->|"Broad"| K["Retrieve Top 20 Chunks"]
    K --> L["Cross-Encoder Reranking"]
    J --> M["Context Construction"]
    L --> M
    M --> N["GPT-OSS 120B Response Generation"]
    N --> O["Update Semantic Cache"]
    O --> P["Display Answer and Diagnostics"]
    G --> P
```

### 5.1 Query Classification Module

The first stage must classify every incoming user query using an LLM.

**Model:** GPT-OSS 120B via Groq.

The classifier must categorize queries into exactly three categories:

1. `FACTUAL`
2. `BROAD`
3. `IRRELEVANT`

#### FACTUAL queries

Direct questions that can generally be answered by retrieving a small number of specific chunks from the troubleshooting guide.

Examples:

- What does error code E001 indicate?
- What is the recommended operating pressure?
- What causes a particular hydraulic system fault?
- What does a specific component do?

#### BROAD queries

Questions requiring multiple pieces of information, potentially spanning different sections of the troubleshooting guide.

Examples:

- Explain the troubleshooting procedure for hydraulic system failures.
- What are the possible reasons for a machine experiencing inconsistent pressure?
- Explain the diagnostic steps to identify and resolve a particular system malfunction.

#### IRRELEVANT queries

Questions unrelated to the Bosch Rexroth troubleshooting guide.

Examples:

- What is the weather in Bangalore?
- Who is the President of India?
- Write a Python program to sort a list.

#### Classifier requirements

- Use GPT-OSS 120B through Groq.
- Provide a carefully designed classification prompt.
- Include classification definitions and examples in the prompt.
- Return a structured classification result.
- Extract and display the predicted category.
- Handle unexpected or malformed LLM outputs gracefully.

Suggested structured output:

```json
{
  "category": "FACTUAL",
  "reason": "The question requests a specific factual detail from the troubleshooting guide."
}
```

#### Irrelevant query handling

If the classifier predicts `IRRELEVANT`, do not execute the RAG retrieval pipeline.

Return a message such as:

"Sorry, this question appears to be outside the scope of the Bosch Rexroth troubleshooting guide. Please ask a question related to the document."

Display the classifier prediction in the UI.

Do not add irrelevant queries to the semantic cache.

### 5.2 Semantic Cache Lookup

For relevant queries, perform semantic cache lookup before query expansion and retrieval.

The semantic cache should support similarity-based matching rather than relying exclusively on exact string matching.

Requirements:

- Generate an embedding of the incoming user query using all-MiniLM-L6-v2.
- Compare the query embedding against existing cache entries.
- Use a configurable similarity threshold.
- If a sufficiently similar cache entry exists, return its cached response directly.
- Skip query expansion, retrieval, reranking and response generation on a cache hit.
- If no suitable entry exists, continue through the appropriate RAG pipeline.
- Store newly generated responses in the cache after successful response generation.

Each cache entry should contain:

- Original user query.
- Query embedding.
- Generated response.
- Query classification.
- Timestamp.
- Retrieval metadata, where applicable.

The cache should be persistent across application restarts.

Implement a simple local persistent solution. A lightweight SQLite-backed cache with stored embeddings is acceptable.

The similarity threshold must be configurable.

The cache must support:

- Cache hits.
- Cache misses.
- Adding new entries.
- Viewing all entries.
- Tracking hit and miss counts.
- Displaying cache activity in real time.

Do not cache failed responses or responses generated without sufficient document evidence.

### 5.3 Query Expansion Module

For every relevant cache-miss query, execute the query expansion module.

**Model:** GPT-OSS 120B via Groq.

The module must:

- Accept the original user query.
- Generate exactly three alternative phrasings of the original query.
- Preserve the original intent.
- Use different wording and terminology where appropriate.
- Avoid generating unrelated questions.
- Return the three expansions in a structured format.

Example:

Original query:

"What could cause low pressure in a hydraulic system?"

Possible expansions:

1. "What are the common reasons for insufficient hydraulic pressure?"
2. "Which faults can lead to reduced pressure in hydraulic circuits?"
3. "What troubleshooting steps can identify the cause of low hydraulic pressure?"

The retrieval process must use the original query along with the three generated expansions.

The four queries should be used to improve retrieval coverage.

Avoid treating the expansions as independent user questions. They must remain semantically aligned with the original question.

### 5.4 Factual Query Retrieval Pipeline

If the classifier identifies the query as `FACTUAL`, execute the following workflow:

1. Receive the original user query.
2. Generate three query expansions.
3. Use the original query and three expansions for retrieval.
4. Retrieve the top 2 most relevant chunks from the FAISS vector store.
5. Consolidate the retrieved chunks.
6. Construct the context for the final LLM.
7. Send the original question and retrieved context to GPT-OSS 120B.
8. Generate the final response.
9. Update the semantic cache.
10. Return the response and retrieval diagnostics to Streamlit.

**Retrieval configuration:**

`TOP_K = 2`

The factual pipeline must not execute cross-encoder reranking.

If retrieval is performed independently for multiple expanded queries, deduplicate the resulting chunks before constructing the final context and maintain a clearly defined overall retrieval limit of two chunks.

### 5.5 Broad Query Retrieval Pipeline

If the classifier identifies the query as `BROAD`, execute the following workflow:

1. Receive the original user query.
2. Generate three query expansions.
3. Use the original query and three expansions for retrieval.
4. Retrieve the top 20 relevant chunks.
5. Pass the retrieved chunks to a cross-encoder reranking model.
6. Reorder the chunks according to their relevance to the original question.
7. Select the most relevant chunks for final context construction.
8. Pass the original question and reranked context to GPT-OSS 120B.
9. Generate the final response.
10. Update the semantic cache.
11. Return the response and retrieval diagnostics to Streamlit.

**Retrieval configuration:**

`TOP_K = 20`

#### Cross-Encoder Reranker

Use a locally executed cross-encoder model.

Recommended model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

Requirements:

- Load the cross-encoder locally.
- Execute reranking on the CPU.
- Score retrieved query-document pairs.
- Sort chunks by descending relevance score.
- Display the reranked chunks and their relevance scores in the interface.

The reranker should use the original user query as the primary query for scoring.

Make the number of final chunks sent to the LLM configurable through a parameter such as `RERANK_TOP_K`.

Use a sensible default of 5.

### 5.6 Final Response Generation

Use GPT-OSS 120B through Groq.

The final generation prompt must:

- Use only the retrieved document context to answer technical questions.
- Provide clear and understandable explanations.
- Avoid inventing troubleshooting procedures, specifications or error-code meanings.
- Explicitly state when the retrieved context does not contain sufficient information.
- Prefer actionable, document-supported troubleshooting guidance.
- Preserve important technical terminology from the source document.
- Include source page references wherever possible.

The final answer should be generated using the original user question, not an expanded query.

The answer must be grounded in the retrieved chunks.

## 6. Streamlit Frontend Requirements

Build the frontend entirely using Python and Streamlit.

The interface should provide a clean, practical dashboard for interacting with the RAG application and monitoring its internal processing.

### 6.1 Main Chat Interface

The central section should contain:

- Application title: Bosch Rexroth Troubleshooting Assistant.
- User question input.
- Submit button.
- Conversation history.
- Final generated answer.

The interface should display user questions and corresponding assistant responses in a conversational format.

Use Streamlit's chat components where appropriate.

### 6.2 Left Sidebar – Previous Questions and Answers

The left sidebar should maintain a history of previously asked questions and their answers.

Requirements:

- Display previous user questions.
- Display corresponding answers.
- Maintain conversation history during the application session.
- Allow users to inspect previous interactions.
- Clearly distinguish user messages from assistant responses.

### 6.3 Main Dashboard – RAG Pipeline Diagnostics

For each newly submitted query, display the following information:

**A. Original Query**

Display the exact question entered by the user.

**B. Classifier Prediction**

Display:

- Predicted category.
- Classifier reasoning.
- Selected processing route.

**C. Query Expansion**

Display all three generated query expansions.

**D. Retrieval Results**

Display:

- Retrieved chunks.
- Chunk content.
- Source filename.
- Original PDF page number.
- Retrieval similarity score, where available.

For broad queries, additionally display:

- Cross-encoder reranking scores.
- Reranked chunk ordering.
- Final chunks selected for generation.

**E. Final Answer**

Display the final GPT-OSS-generated response prominently.

**F. Latency Metrics**

Display execution time for the following stages:

- Classification latency.
- Semantic cache lookup latency.
- Query expansion latency.
- Vector retrieval latency.
- Cross-encoder reranking latency, when applicable.
- Final LLM generation latency.
- Total end-to-end latency.

Display latency in milliseconds or seconds, as appropriate.

For cache hits, display the cache retrieval latency and total response latency.

Use high-resolution timing measurements wherever possible.

### 6.4 Right Sidebar – Semantic Cache Monitoring

Create a dedicated right-hand panel displaying the real-time state of the semantic cache.

The panel should contain:

**A. Cache Statistics**

- Total cache entries.
- Total cache hits.
- Total cache misses.
- Cache hit ratio.
- Number of newly added entries.

**B. Cache Entries**

Display the existing cache entries in a readable format.

For each entry, display:

- Original query.
- Cached answer (expandable).
- Query category.
- Creation timestamp.

**C. Cache Activity**

For each newly submitted question, display:

- Whether the query resulted in a cache hit or miss.
- Similarity score of the closest cache match, if available.
- Whether a new entry was added.
- The cache entry associated with the response.

**D. Real-Time Updates**

The cache panel must update after every interaction.

When a new question is answered and added to the cache, the new entry should immediately become visible.

When an existing entry is reused, update the hit counter.

Provide a manual refresh mechanism if needed.

### 6.5 Interface Layout

The preferred interface layout is:

| Left Section | Center Section | Right Section |
|---|---|---|
| Conversation history | Chat interface | Cache monitoring |
| Previous questions | Original question | Cache statistics |
| Previous answers | Classifier prediction | Cache entries |
| | Query expansions | Cache hit/miss activity |
| | Retrieved chunks | |
| | Reranking results | |
| | Final answer | |
| | Latency metrics | |

Use Streamlit columns or containers to implement this layout.

Ensure the application remains usable on standard desktop screen sizes.

## 7. Semantic Cache Behaviour

The semantic cache is an important component and must be integrated into the main processing workflow.

Expected behaviour:

**Scenario 1: Cache Miss**

1. User submits a question.
2. Classifier identifies the question as factual or broad.
3. Semantic cache performs similarity lookup.
4. No sufficiently similar entry is found.
5. Execute the corresponding RAG pipeline.
6. Generate the final answer.
7. Add the question, response and metadata to the cache.
8. Update the right-hand cache monitoring panel.

**Scenario 2: Cache Hit**

1. User submits a question.
2. Classifier identifies the question as factual or broad.
3. Semantic cache performs similarity lookup.
4. A sufficiently similar entry is found.
5. Return the cached response directly.
6. Skip query expansion and all retrieval operations.
7. Update cache hit statistics.
8. Display the cached response in the chat interface.

The cache must not return unrelated responses simply because two queries have moderately similar embeddings.

Use a configurable similarity threshold and ensure that cache entries are only matched within the relevant document-question domain.

## 8. Error Handling and Reliability

Implement appropriate error handling for:

- Missing or invalid Groq API key.
- Groq API connection failures.
- LLM rate limits.
- LLM timeout errors.
- Malformed classifier output.
- Failed query expansion.
- PDF loading errors.
- Empty PDF extraction.
- FAISS index loading failures.
- Embedding model loading failures.
- Cross-encoder loading failures.
- Empty retrieval results.
- Semantic cache read/write failures.

The application should display meaningful error messages.

Do not expose stack traces, API credentials or sensitive configuration information in the user interface.

If no relevant document context is retrieved, the final LLM must not fabricate an answer.

## 9. Suggested Project Structure

Create a modular Python project with separate scripts for different responsibilities.

Suggested structure:

```text
bosch-rexroth-rag/
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── PRD.md
├── README.md
│
├── .venv/
│
├── data/
│   └── troubleshooting_guide.pdf
│
├── vector_store/
│   └── faiss_index/
│
├── cache/
│   └── semantic_cache.db
│
├── src/
│   ├── config.py
│   ├── document_loader.py
│   ├── document_chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── query_classifier.py
│   ├── query_expansion.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── semantic_cache.py
│   ├── response_generator.py
│   └── rag_pipeline.py
│
├── app.py
│
└── tests/
    ├── test_classifier.py
    ├── test_query_expansion.py
    ├── test_retrieval.py
    └── test_semantic_cache.py
```

The structure is a recommendation. Copilot may make minor adjustments if technically necessary, but should preserve separation of responsibilities.

Avoid unnecessary abstractions and overengineering.

## 10. Configuration Management

Centralize configurable parameters.

Suggested configuration:

```python
LLM_MODEL = "openai/gpt-oss-120b"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 64

FACTUAL_TOP_K = 2
BROAD_TOP_K = 20
RERANK_TOP_K = 5

QUERY_EXPANSION_COUNT = 3

SEMANTIC_CACHE_THRESHOLD = 0.90
```

The cache threshold is an initial configurable value and should be validated through testing rather than assumed to be universally optimal.

Keep model names, retrieval parameters and cache settings configurable without requiring changes throughout the application.

## 11. Performance Requirements

- Embedding generation must run locally on the CPU.
- Cross-encoder reranking must run locally on the CPU.
- Avoid repeatedly loading embedding and reranker models for every query.
- Load models once and reuse them during the application session.
- Persist the FAISS index to avoid unnecessary reprocessing.
- Persist the semantic cache across application restarts.
- Use efficient retrieval and cache lookup operations.
- Track latency independently for each pipeline stage.
- Do not unnecessarily execute retrieval or generation on cache hits.

The Groq API is responsible for remote LLM inference.

## 12. Acceptance Criteria

The application will be considered complete when all the following requirements are satisfied.

### Environment and Setup

- [ ] Python 3.12 virtual environment is created in the working directory.
- [ ] All dependencies are installed inside `.venv`.
- [ ] Existing `.env` credentials are reused.
- [ ] Application can be launched using Streamlit.

### Document Processing

- [ ] PDF loads successfully.
- [ ] Text extraction works across the document.
- [ ] Recursive character splitting uses chunk size 1024 and overlap 64.
- [ ] Page-level metadata is preserved.
- [ ] Embeddings are generated using all-MiniLM-L6-v2.
- [ ] FAISS index is persisted locally.

### Query Classification

- [ ] Every submitted query is classified.
- [ ] Classification uses GPT-OSS 120B via Groq.
- [ ] The three categories are FACTUAL, BROAD and IRRELEVANT.
- [ ] Classifier prediction is displayed in Streamlit.
- [ ] Irrelevant queries do not trigger document retrieval.

### Query Expansion

- [ ] Exactly three expansions are generated.
- [ ] Query expansion uses GPT-OSS 120B.
- [ ] All three expansions are visible in the interface.

### Factual Retrieval

- [ ] Factual queries retrieve a maximum of two chunks.
- [ ] Retrieved chunks are displayed.
- [ ] Cross-encoder reranking is skipped.
- [ ] Final responses use retrieved context.

### Broad Retrieval

- [ ] Broad queries retrieve 20 candidate chunks.
- [ ] Cross-encoder reranking is executed.
- [ ] Reranked chunks are displayed.
- [ ] The top five reranked chunks are used by default for final generation.
- [ ] Final responses use reranked context.

### Semantic Cache

- [ ] Semantic cache lookup happens before query expansion.
- [ ] Cache hits return previously generated answers.
- [ ] Cache misses trigger the appropriate RAG pipeline.
- [ ] New successful responses are added to the cache.
- [ ] Cache persists across application restarts.
- [ ] Hit/miss statistics are updated.
- [ ] Cache entries are visible in Streamlit.

### Frontend

- [ ] Previous questions and answers appear on the left.
- [ ] Chat interface appears in the center.
- [ ] Classifier predictions are displayed.
- [ ] Query expansions are displayed.
- [ ] Retrieved chunks are displayed.
- [ ] Reranking details are displayed for broad queries.
- [ ] Final answers are displayed.
- [ ] Latency metrics are displayed.
- [ ] Semantic cache state appears on the right.
- [ ] Cache activity updates after each question.

## 13. Development and Implementation Instructions for GitHub Copilot

Follow these instructions carefully while implementing the application.

1. First inspect the current working directory and existing files.
2. Identify the existing `.env` file and preserve its contents.
3. Create the Python 3.12 virtual environment.
4. Install all required dependencies inside the virtual environment.
5. Implement the application in small, logically separated modules.
6. Implement document ingestion and FAISS indexing first.
7. Implement the classifier and query expansion modules.
8. Implement the factual and broad retrieval pipelines.
9. Implement cross-encoder reranking.
10. Implement the semantic cache and integrate it into the routing workflow.
11. Implement final response generation.
12. Build the Streamlit frontend.
13. Integrate real-time diagnostics, cache monitoring and latency tracking.
14. Test the individual components.
15. Test the complete end-to-end workflow.

### Additional Instructions

- Do not create unnecessary classes or complicated abstractions.
- Prefer straightforward Python functions and modular scripts.
- Do not put the entire implementation into a single Python file.
- Do not use mock LLM responses in the final application.
- Do not use cloud embeddings.
- Do not replace the specified LLM or embedding model without explicit approval.
- Do not hardcode credentials.
- Do not silently skip requested features.
- Ensure the application is runnable from the project root.
- Provide clear setup and execution instructions in README.md.
- Ensure the application works with the actual Bosch Rexroth PDF.

### Final Deliverables

The completed project must contain:

1. A working Streamlit RAG application.
2. A modular Python backend.
3. PDF ingestion and chunking implementation.
4. FAISS vector database.
5. LLM-based query classification.
6. Three-query expansion module.
7. Factual retrieval pipeline.
8. Broad retrieval pipeline with cross-encoder reranking.
9. Persistent semantic cache.
10. Real-time cache monitoring dashboard.
11. Retrieval and latency diagnostics.
12. `requirements.txt`.
13. `.env.example`.
14. `README.md`.
15. Basic component-level tests.

**Primary objective:** Deliver a functional, easy-to-understand, end-to-end RAG application that demonstrates intelligent query classification, query expansion, adaptive retrieval, reranking and semantic caching using the Bosch Rexroth troubleshooting guide.
