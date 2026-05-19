import pandas as pd
import streamlit as st

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings



st.title("🎬 Movie RAG Chatbot")



CSV_PATH = "IMDB-Movie-Data.csv"


def row_to_document(row):
    text = f"""
Title: {row['Title']}
Director: {row['Director']}
Actors: {row['Actors']}
Year: {row['Year']}
Genre: {row['Genre']}
Rating: {row['Rating']}
Description: {row['Description']}
"""

    return Document(page_content=text)


@st.cache_resource
def load_vector_db():
    df = pd.read_csv(CSV_PATH)
    df = df.fillna("Unknown")

    documents = []

    for _, row in df.iterrows():
        documents.append(row_to_document(row))

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.from_documents(documents[:200], embeddings)

    return vector_db


vector_db = load_vector_db()
question = st.text_input("Ask a movie-related question")
# llm = load_llm()

if question:
    docs = vector_db.similarity_search(question, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Use the following movie information to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    answer = "Interstellar was directed by Christopher Nolan."

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Relevant Movies Found")

    for doc in docs:
        st.write(doc.page_content)
        st.markdown("---")