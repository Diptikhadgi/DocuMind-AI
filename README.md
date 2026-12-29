# DocuMind AI
### Enterprise Knowledge Intelligence Platform

DocuMind AI is an AI-powered document intelligence platform that transforms static PDF documents into searchable knowledge. It enables users to upload documents, retrieve relevant information through semantic search, and generate context-aware answers using Retrieval-Augmented Generation (RAG).

The platform also provides retrieval analytics and AI answer evaluation to assess the relevance, accuracy, and reliability of generated responses.

## Key Features

- **PDF Document Processing:** Upload PDF documents and extract their textual content.
- **Intelligent Text Chunking:** Divide extracted documents into smaller, manageable chunks.
- **Semantic Search:** Retrieve relevant information using vector embeddings.
- **Vector Database:** Store and search document embeddings using ChromaDB.
- **AI-Powered Question Answering:** Generate context-aware answers grounded in retrieved document content.
- **RAG Answer Evaluation:** Evaluate generated answers using Faithfulness, Answer Relevance, and Context Relevance.
- **Retrieval Analytics:** Measure retrieval quality using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and Hit Rate@K.
- **Benchmark Comparison:** Compare retrieval performance at K=3 and K=5.
- **Interactive Dashboard:** Explore document intelligence, retrieval analytics, and evaluation results through a Streamlit interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| LangChain | RAG workflow integration |
| ChromaDB | Vector database |
| Embeddings | Semantic representation of text |
| LLM API | Answer generation and evaluation |
| PyPDF | PDF text extraction |

## System Architecture

DocuMind AI follows a Retrieval-Augmented Generation pipeline.

![DocuMind AI RAG Architecture](assets/architecture.png)

### Document Ingestion Pipeline

1. User uploads a PDF document.
2. Text is extracted from the uploaded PDF.
3. Extracted text is divided into smaller chunks.
4. Embeddings are generated for each chunk.
5. Generated embeddings and associated metadata are stored in ChromaDB.

### Retrieval and Generation Pipeline

1. User submits a question.
2. The retriever performs semantic similarity search.
3. Relevant document chunks are retrieved from ChromaDB.
4. Retrieved context is passed to the language model.
5. The language model generates a context-aware response grounded in the retrieved information.

## Evaluation Framework

### 1. Retrieval Evaluation

The retrieval benchmark measures how effectively the system retrieves relevant document chunks.

Evaluation metrics:

- **Precision@K:** Measures the proportion of retrieved chunks that are relevant.
- **Recall@K:** Measures the proportion of relevant chunks successfully retrieved.
- **Mean Reciprocal Rank (MRR):** Evaluates the ranking position of the first relevant result.
- **Hit Rate@K:** Measures whether at least one relevant result appears in the top K retrieved results.

Benchmark configurations:

- K = 3
- K = 5

### 2. Answer Evaluation

The answer evaluation framework assesses the quality and reliability of generated responses.

- **Faithfulness:** Evaluates whether generated claims are supported by the retrieved context.
- **Answer Relevance:** Measures how directly the generated answer addresses the user's question.
- **Context Relevance:** Evaluates whether the retrieved context is relevant to the question.

## Installation and Setup

### Prerequisites

- Python 3.10 or compatible version.
- Git.
- Required LLM API credentials.

### 1. Clone the Repository

```bash
git clone https://github.com/Diptikhadgi/DocuMind-AI.git
cd DocuMind-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root and add the API credentials required by the application.

Keep API keys and sensitive credentials private. Never commit the `.env` file to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The Streamlit application will start locally in your browser.

## Project Structure

```text
DocuMind-AI/
│
├── app.py
├── app_backup.py
├── inspect_collection.py
├── retrieval_test_cases.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── benchmark_dataset.json
│
├── src/
│   ├── __init__.py
│   ├── chunking.py
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── generator.py
│   ├── retrieval_benchmark.py
│   ├── retriever.py
│   ├── vector_store.py
│   │
│   └── evaluation/
│       ├── __init__.py
│       └── answer_evaluator.py
│
├── test_answer_evaluator.py
├── test_answer_relevance.py
├── test_chunking.py
├── test_context_relevance.py
├── test_embeddings.py
├── test_evaluation.py
├── test_generator.py
├── test_pdf.py
├── test_retriever.py
└── test_vector_store.py
```

## Testing

The project includes individual test scripts covering:

- PDF extraction
- Text chunking
- Embedding generation
- Vector storage
- Semantic retrieval
- Retrieval benchmark evaluation
- Faithfulness evaluation
- Answer relevance evaluation
- Context relevance evaluation

Run individual test scripts using:

```bash
python test_pdf.py
python test_chunking.py
python test_retriever.py
python test_evaluation.py
python test_answer_evaluator.py
python test_answer_relevance.py
python test_context_relevance.py
```

## Future Enhancements

- Support for additional document formats.
- Multi-document conversational search.
- Enhanced retrieval and evaluation techniques.
- Advanced document management.
- Improved analytics and monitoring dashboard.

## Author

**Dipti Khadgi**

Computer Engineering Graduate

GitHub: [Diptikhadgi](https://github.com/Diptikhadgi)

---

*DocuMind AI — Transforming documents into intelligent, searchable knowledge.*