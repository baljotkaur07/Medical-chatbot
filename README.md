# AEVIA Health

### AI-Powered Medical Chatbot | Retrieval-Augmented Generation (RAG)

AEVIA Health is an AI-powered medical chatbot that provides context-aware responses to medical queries using Retrieval-Augmented Generation (RAG). It combines semantic search with Google Gemini to generate responses based on information retrieved from a medical knowledge base.

The application uses browser-based text embeddings and Pinecone vector search, providing an efficient retrieval process while reducing backend memory consumption.

**Live Application:** [AEVIA Health](https://medical-chatbot-2dw0.onrender.com)

---

## Overview

AEVIA Health uses a RAG-based architecture to retrieve relevant information from a medical document collection before generating responses.

By combining document retrieval with Google Gemini, the system provides responses supported by relevant medical context rather than relying entirely on the language model's internal knowledge.

The application is developed using Python, Flask, Pinecone, Google Gemini, and Transformers.js.

## Key Features

- **AI-Powered Conversations:** Generates natural-language responses to medical queries.
- **RAG Integration:** Retrieves relevant medical information to provide contextual responses.
- **Semantic Search:** Identifies relevant document content based on query meaning.
- **Browser-Based Embeddings:** Generates 384-dimensional embeddings using Transformers.js.
- **Vector Search:** Uses Pinecone for similarity-based information retrieval.
- **Conversation History:** Maintains chat history using SQLite.
- **Interactive Interface:** Provides a responsive conversational user experience.
- **Cloud Deployment:** Hosted on Render.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Language Model | Google Gemini |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Runtime | Transformers.js |
| Vector Database | Pinecone |
| Architecture | Retrieval-Augmented Generation (RAG) |
| Database | SQLite |
| Deployment | Render |
| WSGI Server | Gunicorn |

## System Architecture

The application follows a six-step workflow:

1. **User Query:** The user submits a question through the chatbot interface.
2. **Embedding Generation:** Transformers.js converts the query into a 384-dimensional vector in the browser.
3. **Similarity Search:** The generated vector is used to search for relevant records in Pinecone.
4. **Context Retrieval:** Relevant medical document chunks are retrieved from the vector database.
5. **Response Generation:** Retrieved context is passed to Google Gemini to generate a contextual response.
6. **Conversation Storage:** Chat messages are stored in SQLite.

## Project Structure

```text
Medical-chatbot/
│
├── app.py
├── requirements.txt
├── setup.py
├── .gitignore
│
├── src/
│   └── helper.py
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── research/
│
└── README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/baljotkaur07/Medical-chatbot.git
cd Medical-chatbot
```

### Set Up the Environment

```bash
conda create -n medical-chatbot python=3.11 -y
conda activate medical-chatbot
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GOOGLE_API_KEY=your_google_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=medical-bot-minilm
GEMINI_MODEL=gemini-3.5-flash-lite
FLASK_SECRET_KEY=your_secret_key
```

Keep your API keys private and ensure `.env` is included in `.gitignore`.

### Run the Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Deployment

AEVIA Health is deployed on **Render**, using Gunicorn as the WSGI server and environment variables for application configuration.

---

## Author

**Baljot Kaur**

B.Tech – Computer Science and Engineering

GitHub: [@baljotkaur07](https://github.com/baljotkaur07)

**Project Repository:** [AEVIA Health – Medical Chatbot](https://github.com/baljotkaur07/Medical-chatbot)
