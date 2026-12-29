\# DocuMind AI

\### Enterprise Knowledge Intelligence Platform



DocuMind AI is an AI-powered document intelligence platform that enables users to upload PDF documents, retrieve relevant information, and generate context-aware answers using Retrieval-Augmented Generation (RAG).



The platform also includes retrieval analytics and answer evaluation capabilities to measure the quality, relevance, and reliability of AI-generated responses.



\## Key Features



\- \*\*PDF Document Processing:\*\* Upload and extract text from PDF documents.

\- \*\*Intelligent Text Chunking:\*\* Split documents into manageable text chunks.

\- \*\*Semantic Search:\*\* Retrieve relevant document content using embeddings.

\- \*\*Vector Database:\*\* Store and search document embeddings using ChromaDB.

\- \*\*AI-Powered Question Answering:\*\* Generate answers grounded in retrieved document context.

\- \*\*RAG Answer Evaluation:\*\* Evaluate generated answers using:

&#x20; - Faithfulness

&#x20; - Answer Relevance

&#x20; - Context Relevance

\- \*\*Retrieval Analytics:\*\* Measure retrieval performance using:

&#x20; - Precision@K

&#x20; - Recall@K

&#x20; - Mean Reciprocal Rank (MRR)

&#x20; - Hit Rate@K

\- \*\*Benchmark Comparison:\*\* Compare retrieval performance at K=3 and K=5.

\- \*\*Interactive Dashboard:\*\* Explore document intelligence and evaluation results through a Streamlit interface.



\## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Core programming |

| Streamlit | Web application interface |

| LangChain | RAG workflow integration |

| ChromaDB | Vector database |

| Embeddings | Semantic representation |

| LLM API | AI answer generation and evaluation |

| PyPDF | PDF text extraction |



\## RAG Architecture



The application follows a Retrieval-Augmented Generation pipeline:



1\. User uploads a PDF document.

2\. Text is extracted from the PDF.

3\. Extracted text is divided into chunks.

4\. Embeddings are generated for each chunk.

5\. Embeddings are stored in ChromaDB.

6\. User submits a question.

7\. Relevant document chunks are retrieved through semantic search.

8\. Retrieved context is passed to the language model.

9\. The model generates a context-aware answer.



\## Evaluation Framework



\### Retrieval Evaluation



The retrieval benchmark evaluates how effectively the system retrieves relevant document chunks.



\- Precision@K

\- Recall@K

\- Mean Reciprocal Rank (MRR)

\- Hit Rate@K



Benchmark configurations:

\- K = 3

\- K = 5



\### Answer Evaluation



The answer evaluation framework measures:



\- \*\*Faithfulness:\*\* Checks whether generated claims are supported by retrieved context.

\- \*\*Answer Relevance:\*\* Measures how directly the generated answer addresses the question.

\- \*\*Context Relevance:\*\* Measures how relevant the retrieved context is to the question.



\## Installation and Setup



\### 1. Clone the Repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd DocuMind-AI

```



\### 2. Create a Virtual Environment



```bash

python -m venv venv

```



\### 3. Activate the Environment



Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 4. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 5. Configure Environment Variables



Create a `.env` file and configure the required API credentials.



Never commit API keys or sensitive credentials to GitHub.



\### 6. Run the Application



```bash

streamlit run app.py

```



\## Project Structure



```text

DocuMind-AI/

│

├── app.py

├── src/

│   ├── embeddings.py

│   ├── vector\_store.py

│   ├── retriever.py

│   └── ...

│

├── data/

├── tests/

├── requirements.txt

├── README.md

└── .gitignore

```



\*Note: Update the project structure to match the actual repository.\*



\## Testing



The project includes individual tests for:



\- PDF extraction

\- Text chunking

\- Embedding generation

\- Vector storage

\- Semantic retrieval

\- Retrieval benchmark evaluation

\- Faithfulness evaluation

\- Answer relevance evaluation

\- Context relevance evaluation



Run individual test scripts using:



```bash

python test\_answer\_evaluator.py

python test\_context\_relevance.py

```



\## Future Enhancements



\- Support for additional document formats.

\- Multi-document conversational search.

\- Improved evaluation and monitoring.

\- Advanced document management.

\- Enhanced analytics dashboard.



\## Author



\*\*Dipti Khadgi\*\*



Computer Engineering Graduate



\---



\*DocuMind AI — Transforming documents into intelligent, searchable knowledge.\*

