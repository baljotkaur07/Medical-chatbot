
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

import os
import sqlite3
import uuid
import logging
import math
from datetime import datetime


# ==========================================
# ENVIRONMENT
# ==========================================

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "medimind-local-secret-key"
)

app.config["JSON_SORT_KEYS"] = False
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# CONFIGURATION
# ==========================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "medical-bot-minilm"
)

DATABASE = os.path.join(
    app.root_path,
    "chat_history.db"
)

pinecone_index = None
llm = None
initialization_error = None


# ==========================================
# DATABASE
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

    logging.info("Database initialized.")


def create_conversation():

    conversation_id = str(uuid.uuid4())

    with get_db() as db:

        db.execute(
            """
            INSERT INTO conversations (id, title, created_at)
            VALUES (?, ?, ?)
            """,
            (
                conversation_id,
                "New conversation",
                datetime.now().isoformat()
            )
        )

    return conversation_id


def save_message(conversation_id, role, content):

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
                datetime.now().isoformat()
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

    history = []

    for row in reversed(rows):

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
# INITIALIZE PINECONE + GEMINI
# ==========================================

def initialize_chatbot():

    global pinecone_index, llm, initialization_error

    try:

        logging.info("Initializing MediMind AI...")

        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing.")

        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is missing.")

        # Direct Pinecone connection.
        # No MiniLM model is loaded here.

        pc = Pinecone(api_key=PINECONE_API_KEY)

        pinecone_index = pc.Index(INDEX_NAME)

        logging.info("Pinecone connected: %s", INDEX_NAME)

        # Gemini initialization

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3,
            max_output_tokens=500
        )

        initialization_error = None

        logging.info("Gemini initialized: %s", GEMINI_MODEL)
        logging.info("MediMind AI initialized successfully.")

    except Exception as error:

        pinecone_index = None
        llm = None

        initialization_error = str(error)

        logging.exception("Chatbot initialization failed.")


# ==========================================
# VALIDATE BROWSER EMBEDDING
# ==========================================

def validate_embedding(vector):

    if not isinstance(vector, list):
        return False

    if len(vector) != 384:
        return False

    for value in vector:

        if isinstance(value, bool):
            return False

        if not isinstance(value, (int, float)):
            return False

        if not math.isfinite(value):
            return False

    return True


# ==========================================
# RETRIEVE DOCUMENTS FROM PINECONE
# ==========================================

def retrieve_documents(vector):

    result = pinecone_index.query(
        vector=vector,
        top_k=3,
        include_metadata=True
    )

    documents = []

    for match in result.matches:

        metadata = match.metadata or {}

        content = metadata.get("text", "")

        if content:

            documents.append(content)

    return documents


# ==========================================
# GENERATE MEDICAL ANSWER
# ==========================================

def generate_answer(question, documents, history):

    context = "\n\n".join(documents)

    if not context.strip():
        context = "No relevant medical information was retrieved."

    system_prompt = f"""
You are MediMind AI, a medical knowledge assistant.

Your purpose is to explain medical information
clearly, simply and responsibly.

Instructions:

1. Explain medical concepts in easy language.
2. Keep answers relevant to the user's question.
3. Use short headings or bullet points when useful.
4. Use the provided medical context as your primary source.
5. If the context does not contain sufficient information,
   clearly mention that.
6. Never invent medical facts or references.
7. Never provide a definitive medical diagnosis.
8. Do not prescribe medicines or personalized treatments.
9. For serious or worsening symptoms, advise the user
   to seek medical attention.
10. Encourage consultation with qualified healthcare
    professionals for personal medical decisions.
11. Avoid repetitive disclaimers.
12. Do not claim to be a human doctor.
13. Use conversation history to understand follow-up questions.

Medical Context:

{context}
"""

    messages = [
        SystemMessage(content=system_prompt)
    ]

    messages.extend(history)

    messages.append(
        HumanMessage(content=question)
    )

    response = llm.invoke(messages)

    answer = response.content

    if isinstance(answer, list):

        answer = " ".join(
            item.get("text", "")
            for item in answer
            if isinstance(item, dict)
        )

    if not answer:
        raise ValueError("Gemini returned an empty answer.")

    return str(answer)


# ==========================================
# INITIALIZE APPLICATION
# ==========================================

initialize_database()
initialize_chatbot()


# ==========================================
# HOME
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
# CHAT
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    user_question = (
        data.get("message")
        or data.get("question")
        or ""
    )

    user_question = user_question.strip()

    conversation_id = data.get("conversation_id")
    browser_vector = data.get("embedding")

    if not user_question:

        return jsonify({
            "success": False,
            "error": "Please enter a message."
        }), 400

    if not validate_embedding(browser_vector):

        return jsonify({
            "success": False,
            "error": "Invalid embedding. Expected 384 numerical values."
        }), 400

    if pinecone_index is None or llm is None:

        return jsonify({
            "success": False,
            "error": "MediMind AI is currently unavailable.",
            "details": initialization_error
        }), 503

    try:

        logging.info("New chat request received.")

        # Verify conversation

        if conversation_id:

            with get_db() as db:

                existing = db.execute(
                    """
                    SELECT id FROM conversations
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

        # Get previous history before saving current question

        chat_history = get_chat_history(
            conversation_id,
            limit=10
        )

        save_message(
            conversation_id,
            "user",
            user_question
        )

        # Direct vector search

        logging.info("Querying Pinecone using browser embedding.")

        documents = retrieve_documents(browser_vector)

        logging.info(
            "Retrieved %s medical documents.",
            len(documents)
        )

        # Gemini answer

        answer = generate_answer(
            user_question,
            documents,
            chat_history
        )

        save_message(
            conversation_id,
            "assistant",
            answer
        )

        logging.info("Response generated successfully.")

        return jsonify({
            "success": True,
            "conversation_id": conversation_id,
            "question": user_question,
            "answer": answer
        })

    except Exception as error:

        logging.exception("Chat request failed.")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ==========================================
# GET CONVERSATIONS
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

        logging.exception("Conversation history error.")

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

        logging.exception("Loading conversation failed.")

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

        logging.exception("Deleting conversation failed.")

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
        "chatbot_initialized": (
            pinecone_index is not None and llm is not None
        ),
        "initialization_error": initialization_error,
        "assistant": "AEVIA",
        "model": GEMINI_MODEL,
        "index": INDEX_NAME,
        "embedding_model": "Xenova/all-MiniLM-L6-v2",
        "embedding_dimensions": 384,
        "embedding_location": "Browser",
        "memory": "SQLite conversation history"
    })


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False,
        host="127.0.0.1",
        port=5000
    )
