
from flask import Flask, render_template, request, jsonify, session
from src.helper import embedding

from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import HumanMessage, AIMessage

from dotenv import load_dotenv

import os
import sqlite3
import uuid
import logging
from datetime import datetime


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()


# ==========================================
# APP CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "medimind-local-secret-key"
)

app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# API CONFIGURATION
# ==========================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# ==========================================
# PINECONE CONFIGURATION
# ==========================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "medical-bot-minilm"
)


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

DATABASE = os.path.join(
    app.root_path,
    "chat_history.db"
)


qa_chain = None
initialization_error = None


# ==========================================
# DATABASE FUNCTIONS
# ==========================================

def get_db():

    connection = sqlite3.connect(DATABASE)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():

    with get_db() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

    logging.info("MediMind AI database initialized.")


def create_conversation():

    conversation_id = str(uuid.uuid4())

    created_at = datetime.now().isoformat()

    with get_db() as db:

        db.execute(
            """
            INSERT INTO conversations (id, title, created_at)
            VALUES (?, ?, ?)
            """,
            (
                conversation_id,
                "New conversation",
                created_at
            )
        )

    return conversation_id


def save_message(conversation_id, role, content):

    created_at = datetime.now().isoformat()

    with get_db() as db:

        db.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                str(content),
                created_at
            )
        )

        if role == "user":

            title = content.replace("\n", " ").strip()

            if len(title) > 45:
                title = title[:45] + "..."

            db.execute(
                """
                UPDATE conversations
                SET title = ?
                WHERE id = ?
                AND title = 'New conversation'
                """,
                (title, conversation_id)
            )


# ==========================================
# CONVERSATION MEMORY
# ==========================================

def get_chat_history(conversation_id, limit=10):

    with get_db() as db:

        rows = db.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conversation_id, limit)
        ).fetchall()

    rows = list(reversed(rows))

    history = []

    for row in rows:

        if row["role"] == "user":

            history.append(
                HumanMessage(content=row["content"])
            )

        elif row["role"] == "assistant":

            history.append(
                AIMessage(content=row["content"])
            )

    return history


# ==========================================
# INITIALIZE MEDIMIND AI
# ==========================================

def initialize_chatbot():

    global qa_chain, initialization_error

    try:

        logging.info("Initializing MediMind AI...")

        # Check API keys

        if not GOOGLE_API_KEY:

            raise ValueError(
                "GOOGLE_API_KEY is missing in .env file."
            )

        if not PINECONE_API_KEY:

            raise ValueError(
                "PINECONE_API_KEY is missing in .env file."
            )

        # Load MiniLM embeddings

        embeddings = embedding

        logging.info(
            "MiniLM embeddings loaded successfully."
        )

        # Connect to existing Pinecone index

        logging.info(
            "Connecting to Pinecone index: %s",
            INDEX_NAME
        )

        vector_store = PineconeVectorStore.from_existing_index(
            index_name=INDEX_NAME,
            embedding=embeddings
        )

        logging.info("Pinecone connected successfully.")

        # Create retriever

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        logging.info("Retriever created successfully.")

        # Initialize Gemini

        logging.info("Connecting to Gemini...")

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3,
            max_output_tokens=500
        )

        logging.info(
            "Gemini client initialized: %s",
            GEMINI_MODEL
        )

        # System prompt

        system_prompt = """
You are MediMind AI, a medical knowledge assistant.

Your purpose is to help users understand medical
information in a clear, simple and responsible way.

Use the provided medical context to answer questions.

Instructions:

1. Explain medical concepts in easy language.
2. Keep answers relevant to the user's question.
3. Organize longer answers using short headings or bullet points.
4. Use the provided medical context as your primary source.
5. If the context does not contain enough information,
   clearly say that sufficient information is unavailable.
6. Never invent medical facts or references.
7. Do not provide a definitive medical diagnosis.
8. Do not prescribe medicines or personalized treatments.
9. For serious or worsening symptoms, advise the user
   to seek medical attention.
10. Encourage users to consult qualified healthcare
    professionals for personal medical decisions.
11. Avoid unnecessary greetings and repetitive disclaimers.
12. Do not claim to be a human doctor.
13. Use conversation history to understand follow-up questions.
14. When a user says "it", "they", "this" or "that",
    use previous conversation to understand the reference.

Medical Context:
{context}
"""

        # Chat prompt with memory

        prompt = ChatPromptTemplate.from_messages([

            ("system", system_prompt),

            MessagesPlaceholder(
                variable_name="chat_history"
            ),

            ("human", "{input}")

        ])

        # Create document chain

        document_chain = create_stuff_documents_chain(
            llm,
            prompt
        )

        logging.info(
            "Document chain created successfully."
        )

        # Create RAG retrieval chain

        qa_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        initialization_error = None

        logging.info("MediMind AI initialized successfully.")
        logging.info("Model: %s", GEMINI_MODEL)
        logging.info("Index: %s", INDEX_NAME)
        logging.info("MiniLM embeddings enabled.")
        logging.info("Conversation memory enabled.")

    except Exception as error:

        qa_chain = None

        initialization_error = str(error)

        logging.exception(
            "MediMind AI initialization failed."
        )


# ==========================================
# INITIALIZE DATABASE AND CHATBOT
# ==========================================

initialize_database()
initialize_chatbot()


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/", methods=["GET"])
def index():

    return render_template("index.html")


# ==========================================
# NEW CHAT
# ==========================================

@app.route("/api/new-chat", methods=["POST"])
def new_chat():

    try:

        conversation_id = create_conversation()

        session["conversation_id"] = conversation_id

        return jsonify({

            "success": True,

            "conversation_id": conversation_id

        })

    except Exception:

        logging.exception("New conversation error.")

        return jsonify({

            "success": False,

            "error": "Unable to create a new conversation."

        }), 500


# ==========================================
# CHAT API
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    # Accept JSON or form data

    if request.is_json:

        data = request.get_json(silent=True) or {}

        user_question = (
            data.get("message")
            or data.get("question")
            or ""
        ).strip()

        conversation_id = data.get("conversation_id")

    else:

        user_question = request.form.get(
            "message",
            ""
        ).strip()

        conversation_id = session.get("conversation_id")

    # Validate question

    if not user_question:

        return jsonify({

            "success": False,

            "error": "Please enter a message."

        }), 400

    # Check chatbot initialization

    if qa_chain is None:

        return jsonify({

            "success": False,

            "error": "MediMind AI is currently unavailable.",

            "details": initialization_error

        }), 503

    try:

        logging.info("New chat request received.")

        # Verify existing conversation

        if conversation_id:

            with get_db() as db:

                existing = db.execute(
                    """
                    SELECT id
                    FROM conversations
                    WHERE id = ?
                    """,
                    (conversation_id,)
                ).fetchone()

            if not existing:

                conversation_id = None

        # Create conversation if required

        if not conversation_id:

            conversation_id = create_conversation()

        session["conversation_id"] = conversation_id

        # Get previous chat history

        chat_history = get_chat_history(
            conversation_id,
            limit=10
        )

        # Save user message

        save_message(
            conversation_id,
            "user",
            user_question
        )

        logging.info("User question received.")

        # Retrieve documents and generate answer

        logging.info(
            "Running Pinecone + MiniLM + Gemini RAG chain..."
        )

        response = qa_chain.invoke({

            "input": user_question,

            "chat_history": chat_history

        })

        # Extract answer

        answer = response.get("answer")

        if not answer:

            raise ValueError(
                "The RAG chain returned an empty answer."
            )

        if not isinstance(answer, str):

            answer = str(answer)

        # Save assistant response

        save_message(
            conversation_id,
            "assistant",
            answer
        )

        logging.info(
            "MediMind AI response generated successfully."
        )

        return jsonify({

            "success": True,

            "conversation_id": conversation_id,

            "question": user_question,

            "answer": answer

        })

    except Exception as error:

        logging.exception(
            "Chat request failed."
        )

        return jsonify({

            "success": False,

            "error": str(error)

        }), 500


# ==========================================
# GET ALL CONVERSATIONS
# ==========================================

@app.route("/api/conversations", methods=["GET"])
def get_conversations():

    try:

        with get_db() as db:

            conversations = db.execute(
                """
                SELECT id, title, created_at
                FROM conversations
                ORDER BY created_at DESC
                """
            ).fetchall()

        return jsonify([

            dict(item) for item in conversations

        ])

    except Exception:

        logging.exception(
            "Conversation history error."
        )

        return jsonify({

            "success": False,

            "error": "Unable to load conversations."

        }), 500


# ==========================================
# GET OLD MESSAGES
# ==========================================

@app.route(
    "/api/conversations/<conversation_id>",
    methods=["GET"]
)
def get_conversation(conversation_id):

    try:

        with get_db() as db:

            conversation = db.execute(
                """
                SELECT *
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,)
            ).fetchone()

            if not conversation:

                return jsonify({

                    "success": False,

                    "error": "Conversation not found."

                }), 404

            messages = db.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,)
            ).fetchall()

        session["conversation_id"] = conversation_id

        return jsonify({

            "success": True,

            "conversation": dict(conversation),

            "messages": [

                dict(item) for item in messages

            ]

        })

    except Exception:

        logging.exception(
            "Loading conversation failed."
        )

        return jsonify({

            "success": False,

            "error": "Unable to load this conversation."

        }), 500


# ==========================================
# DELETE CONVERSATION
# ==========================================

@app.route(
    "/api/conversations/<conversation_id>",
    methods=["DELETE"]
)
def delete_conversation(conversation_id):

    try:

        with get_db() as db:

            db.execute(
                """
                DELETE FROM messages
                WHERE conversation_id = ?
                """,
                (conversation_id,)
            )

            result = db.execute(
                """
                DELETE FROM conversations
                WHERE id = ?
                """,
                (conversation_id,)
            )

            if result.rowcount == 0:

                return jsonify({

                    "success": False,

                    "error": "Conversation not found."

                }), 404

        if session.get("conversation_id") == conversation_id:

            session.pop("conversation_id", None)

        return jsonify({

            "success": True,

            "message": "Conversation deleted."

        })

    except Exception:

        logging.exception(
            "Deleting conversation failed."
        )

        return jsonify({

            "success": False,

            "error": "Unable to delete conversation."

        }), 500


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({

        "status": "running",

        "chatbot_initialized": qa_chain is not None,

        "initialization_error": initialization_error,

        "assistant": "MediMind AI",

        "model": GEMINI_MODEL,

        "index": INDEX_NAME,

        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",

        "embedding_dimensions": 384,

        "memory": "SQLite conversation buffer"

    })


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(

        debug=True,

        use_reloader=False,

        host="127.0.0.1",

        port=5000

    )
