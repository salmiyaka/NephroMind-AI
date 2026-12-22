# NephroMind AI – Medical Document Intelligence System

An AI-powered Chronic Kidney Disease (CKD) knowledge assistant built using Retrieval-Augmented Generation (RAG), hybrid search and Google Gemini.

## Overview

NephroMind AI is an AI-powered medical document intelligence system designed to answer questions related to Chronic Kidney Disease (CKD) using trusted medical literature, particularly the KDIGO 2024 Clinical Practice Guideline.

The system retrieves relevant information from medical documents and generates context-grounded answers with source citations. It combines semantic search, keyword-based retrieval and Large Language Models to improve information retrieval and answer generation.

**Purpose:** Educational and research support. This application is not intended for medical diagnosis or treatment.

## Key Features

- **Medical Document Processing:** Extracts and processes text from medical PDF documents.
- **Text Chunking:** Divides extracted content into smaller overlapping chunks for efficient retrieval.
- **Local Embeddings:** Generates document embeddings using FastEmbed.
- **Vector Search:** Uses FAISS for semantic similarity search.
- **Hybrid Retrieval:** Combines FAISS vector search and BM25 keyword retrieval.
- **AI Answer Generation:** Integrates Google Gemini API to generate answers based on retrieved medical context.
- **Citation Verification:** Checks source references and citation validity.
- **Evidence Verification:** Performs lexical evidence checks on retrieved content.
- **Interactive Chat Interface:** Provides a conversational interface using Chainlit.
- **User Authentication:** Supports login-based access.
- **Persistent Chat History:** Stores conversations using SQLite.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| AI Model | Google Gemini API |
| RAG Framework | Custom RAG Pipeline |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Library | FastEmbed |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Search Technique | Hybrid Retrieval |
| User Interface | Chainlit |
| Database | SQLite |
| PDF Processing | PyPDF |
| Environment Management | python-dotenv |

## System Architecture

```text
             Medical PDF Documents
                       |
                       v
                PDF Text Extraction
                       |
                       v
                  Text Chunking
                       |
                       v
              Local Embedding Model
                       |
                       v
                 FAISS Index
                       |
                       v
              User Question (Query)
                       |
                       v
             Hybrid Retrieval System
                 /           \
                v             v
          FAISS Search     BM25 Search
                \             /
                 \           /
                       |
                       v
              Relevant Documents
                       |
                       v
              Google Gemini API
                       |
                       v
              Answer Generation
                       |
                       v
             Citation Verification
                       |
                       v
             Chainlit Chat Interface
                       |
                       v
                Final Answer
```

## How It Works

1. **Document Extraction:** Medical PDF documents are converted into text using PyPDF.
2. **Text Chunking:** Extracted text is divided into smaller chunks with overlapping content.
3. **Embedding Generation:** FastEmbed converts text chunks into numerical vector representations.
4. **Vector Indexing:** FAISS stores the generated embeddings for similarity-based retrieval.
5. **Hybrid Retrieval:** FAISS and BM25 retrieve relevant content using semantic and keyword-based search.
6. **Answer Generation:** Retrieved content is passed to Google Gemini to generate a context-grounded response.
7. **Citation Verification:** The system checks citation references and performs preliminary lexical evidence verification.
8. **Response Display:** Chainlit displays the generated answer, source citations and verification information.

## Retrieval Configuration

| Parameter | Configuration |
|---|---|
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Dimension | 384 |
| Total Document Chunks | 1,259 |
| Target Chunk Size | 1,000 characters |
| Chunk Overlap | 150 characters |
| FAISS Retrieval Weight | 0.6 |
| BM25 Retrieval Weight | 0.4 |
| RRF Constant | 60 |
| Retrieved Candidate Documents | 20 |
| Final Retrieved Chunks | 5 |

## Project Structure

```text
NephroMind-AI/
│
├── app/
│   └── pages/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── kdigo_faiss_local.index
│       └── kdigo_metadata_local.json
│
├── models/
│
├── src/
│   ├── rag/
│   │   ├── answer_generator.py
│   │   ├── citation_verifier.py
│   │   ├── embedding_generator.py
│   │   └── retriever.py
│   │
│   └── document_processing/
│       ├── pdf_extractor.py
│       └── text_chunker.py
│
├── notebooks/
├── reports/
│
├── chainlit_app.py
├── init_chat_db.py
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above describes the intended organization. Keep the actual folder and file names consistent with the uploaded repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/salmiyaka/NephroMind-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd NephroMind-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root directory.

Add the following variables:

```env
GOOGLE_API_KEY=your_gemini_api_key
NEPHROMIND_LOGIN_USERNAME=your_username
NEPHROMIND_LOGIN_PASSWORD=your_password
CHAINLIT_AUTH_SECRET=your_random_secret
```

Obtain a Gemini API key from:

https://aistudio.google.com/apikey

**Security:** Never upload your `.env` file or expose API keys and passwords in the repository.

### 7. Run the Application

```bash
chainlit run chainlit_app.py -w
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8000
```

Log in using the credentials configured in your `.env` file.

## Example Query

**Question:** What are the risk factors for Chronic Kidney Disease?

NephroMind AI retrieves relevant information from the KDIGO guideline and generates a response with source citations and verification details.

## Data Source

The project uses the KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of Chronic Kidney Disease.

Official source: https://kdigo.org/guidelines/ckd-evaluation-and-management/

The original guideline PDF is not included in this repository. Users should obtain it from the official source and follow its applicable terms.

## Current Implementation Status

- Medical PDF text extraction
- Document chunking
- Local embedding generation
- FAISS vector indexing
- BM25 keyword retrieval
- Hybrid search implementation
- Gemini-based answer generation
- Citation and lexical evidence verification
- Chainlit chat interface
- Login authentication
- SQLite-based persistent chat history

## Future Enhancements

- Multi-document RAG support
- RAG evaluation dashboard
- Interactive PDF evidence viewer
- User feedback and answer quality analysis
- Knowledge analytics dashboard

## Limitations

- The current knowledge base is based on the configured KDIGO guideline.
- Evidence verification uses lexical matching and does not establish clinical correctness.
- Generated answers may contain inaccuracies and should be checked against the original medical sources.
- The application is intended for educational and research purposes only.

## Disclaimer

NephroMind AI is an educational and research-oriented AI project. It is not a medical device and does not provide medical diagnosis, treatment recommendations or professional medical advice. Always consult qualified healthcare professionals for medical decisions.

## Author

**Salmiya K A**

GitHub: https://github.com/salmiyaka

LinkedIn: https://www.linkedin.com/in/salmiya-k-a-9675b6428/

---

Developed as a Data Science and AI/ML portfolio project.
