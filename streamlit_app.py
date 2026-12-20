
import os
import streamlit as st

from dotenv import load_dotenv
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

load_dotenv()

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AEVIA Health",
    page_icon="A",
    layout="centered"
)

# =====================================
# ENVIRONMENT VARIABLES
# =====================================

def get_secret(key, default=None):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


GOOGLE_API_KEY = get_secret("GOOGLE_API_KEY")
PINECONE_API_KEY = get_secret("PINECONE_API_KEY")

GEMINI_MODEL = get_secret(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

INDEX_NAME = get_secret(
    "PINECONE_INDEX_NAME",
    "medical-bot-minilm"
)

# =====================================
# CHATBOT INITIALIZATION
# =====================================

@st.cache_resource
def initialize_chatbot():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing.")

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing.")

    vector_store = PineconeVectorStore.from_existing_index(
        index_name=INDEX_NAME,
        embedding=embedding
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3,
        max_output_tokens=500
    )

    system_prompt = """
You are AEVIA Health, a responsible medical knowledge assistant.

Help users understand medical information in simple language.

Instructions:
1. Explain medical concepts clearly.
2. Use the provided medical context as your primary source.
3. If information is unavailable, say so clearly.
4. Never invent medical facts or references.
5. Do not provide definitive medical diagnoses.
6. Do not prescribe medicines or personalized treatments.
7. For serious or worsening symptoms, recommend medical attention.
8. Encourage consultation with qualified healthcare professionals.
9. Use conversation history for follow-up questions.
10. Do not claim to be a human doctor.

Medical Context:
{context}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    return create_retrieval_chain(
        retriever,
        document_chain
    )


# =====================================
# SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("AEVIA Health")

    st.caption("Your medical knowledge assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    st.caption("PRIVATE MEDICAL KNOWLEDGE ASSISTANT")

    st.caption(
        "For educational purposes only. "
        "Not a substitute for professional medical advice."
    )


# =====================================
# MAIN INTERFACE
# =====================================

st.title("AEVIA Health")

st.caption("Understand health information with AI assistance.")

st.divider()

if not st.session_state.messages:

    st.markdown("### How can I help you today?")

    st.write(
        "Ask questions about medical conditions, "
        "symptoms, health concepts and general medical knowledge."
    )


# =====================================
# DISPLAY CHAT HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================
# USER INPUT
# =====================================

user_question = st.chat_input(
    "Ask your health question..."
)

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Searching medical knowledge..."):

                qa_chain = initialize_chatbot()

                response = qa_chain.invoke({
                    "input": user_question,
                    "chat_history": st.session_state.chat_history[-10:]
                })

                answer = response.get("answer", "")

                if not answer:
                    answer = "I could not generate a response. Please try again."

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            st.session_state.chat_history.extend([
                HumanMessage(content=user_question),
                AIMessage(content=answer)
            ])

        except Exception as error:

            st.error(
                "AEVIA Health could not process your request."
            )

            st.exception(error)
