# AEVIA Health – AI-Powered Medical Chatbot

AEVIA Health is an AI-powered medical chatbot that helps users understand medical information through natural conversations. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from a medical knowledge base and generate context-aware responses.

## Features

- AI-powered medical question answering
- Retrieval-Augmented Generation (RAG)
- Medical knowledge retrieval using Pinecone
- Context-aware conversations
- Local LLM integration using Ollama
- Chat history management using SQLite
- Interactive chatbot interface

## Technology Stack

- **Frontend:** HTML, CSS
- **Backend:** Python, Flask
- **LLM:** Ollama (Qwen 2.5 3B)
- **Embeddings:** Hugging Face Sentence Transformers
- **Vector Database:** Pinecone
- **Framework:** LangChain
- **Database:** SQLite
- **Deployment:** AWS EC2 (Ubuntu)

## Requirements

### Software Requirements
- Python 3.11
- Flask
- LangChain
- Pinecone
- Hugging Face Sentence Transformers
- Ollama
- SQLite
- Git

### Cloud Requirements
- AWS account
- AWS EC2 instance (Ubuntu)
- Minimum 8 GB RAM (16 GB recommended)
- SSH access

### API Configuration
- Pinecone API Key
- Pinecone Index Name
- Flask Secret Key
- Ollama model: `qwen2.5:3b`

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/baljotkaur07/Medical-chatbot.git

cd Medical-chatbot
```

**2. Create and activate the Conda environment**

```bash
conda create -n medical-chatbot python=3.11 -y

conda activate medical-chatbot
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Install Ollama and download the model**

Download Ollama: https://ollama.com/download

```bash
ollama pull qwen2.5:3b
```

**5. Configure environment variables**

Create a `.env` file:

```env
PINECONE_API_KEY=your_api_key
PINECONE_INDEX_NAME=medical-bot
FLASK_SECRET_KEY=your_secret_key
OLLAMA_MODEL=qwen2.5:3b
```

**6. Run the application**

```bash
python app.py
```

Open in your browser:

```text
http://127.0.0.1:5000
```

## AWS Deployment

AEVIA Health is designed to be deployed on an AWS EC2 Ubuntu instance.

Deployment tools:
- AWS EC2
- Ubuntu Server
- Gunicorn
- Nginx
- Ollama

The Flask application and Ollama model run on EC2, while Pinecone provides the hosted vector database.

## Important Notes

- Keep API keys and `.env` credentials private.
- An existing Pinecone index populated with the required embeddings is needed.
- Ensure sufficient EC2 RAM for running Ollama.
- Use persistent storage for SQLite chat history.
- AWS hosting may incur charges.

## Author

**Baljot Kaur**

B.Tech Computer Science and Engineering

GitHub repo: "https://github.com/baljotkaur07/Medical-chatbot.git"

