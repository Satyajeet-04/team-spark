import os
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================= LOAD DATA =================
DATA_FILE = "kcc_dataset.csv"

if not os.path.exists(DATA_FILE):
    st.error("Dataset file (kcc_dataset.csv) not found. Please download it from Kaggle.")
    st.stop()

data = pd.read_csv(DATA_FILE)
data = data[["question", "answer"]].dropna()
data["question"] = data["question"].str.lower()

# ================= TRAIN TF-IDF MODEL =================
@st.cache_resource
def train_model(questions):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(questions)
    return vectorizer, vectors

vectorizer, question_vectors = train_model(data["question"])

# ================= STREAMLIT UI =================
st.set_page_config(page_title="KrishiSahay", layout="centered")
st.title("🌾 KrishiSahay – Agricultural Query Assistant")
st.caption("Powered by Kisan Call Centre (KCC) data")

# Chat memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ================= SEARCH FUNCTION =================
def find_best_answer(query):
    query_vec = vectorizer.transform([query.lower()])
    scores = cosine_similarity(query_vec, question_vectors)
    best_idx = scores.argmax()
    best_score = scores[0][best_idx]

    if best_score > 0.15:  # similarity threshold
        return data.iloc[best_idx]["answer"]
    return None

# ================= CHAT INPUT =================
user_input = st.chat_input("Ask your farming question...")

if user_input:
    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            answer = find_best_answer(user_input)

            if answer:
                response = f"**Official KCC Answer:**\n\n{answer}"
            else:
                response = (
                    "I could not find a close answer in the Kisan Call Centre database. "
                    "Please try rephrasing your question."
                )

            st.write(response)

    # Store assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

# ================= FOOTER =================
st.markdown("---")
st.caption(
    "⚠️ Answers are retrieved from historical Kisan Call Centre data."
)
