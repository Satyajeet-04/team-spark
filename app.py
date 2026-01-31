import streamlit as st
import pandas as pd
import faiss
import pickle
import os
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

# 1. SETUP & CONFIG
load_dotenv()
st.set_page_config(page_title="KrishiSahay AI", page_icon="🌾")
st.title("🌾 KrishiSahay – AI Agriculture Assistant")

# Initialize Gemini
# Make sure your .env has GOOGLE_API_KEY=your_key
GEMINI_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_KEY:
    st.error("Missing GOOGLE_API_KEY in .env file!")
    st.stop()

client = genai.Client(api_key=GEMINI_KEY)

@st.cache_resource
def load_embed_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_embed_model()

# 2. DATA ENGINE (Built-in)
def build_database():
    st.info("Creating fresh database...")
    data = {
        "question": [
            "how to control rice blast", 
            "fertilizer for tomatoes",
            "how to save rice from pests",
            "best month for wheat sowing"
        ],
        "answer": [
            "Use Tricyclazole 75 WP at 0.6g per liter of water.",
            "Apply NPK 10:26:26 at the rate of 50kg per acre.",
            "Use Neem oil spray (3ml/L) or Pheromone traps.",
            "November is the ideal time for sowing wheat in North India."
        ]
    }
    df = pd.DataFrame(data)
    df.to_csv("kcc_dataset.csv", index=False)
    
    embeddings = embed_model.encode(df['question'].tolist())
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    
    faiss.write_index(index, "kcc_index.faiss")
    with open("metadata.pkl", "wb") as f:
        pickle.dump(df.to_dict('records'), f)
    st.success("Database Ready!")

# Check if files exist, if not, build them
if not os.path.exists("kcc_index.faiss"):
    build_database()

# 3. RAG LOGIC
def get_advice(query):
    # Search Offline FAISS
    index = faiss.read_index("kcc_index.faiss")
    with open("metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    
    query_vec = embed_model.encode([query])
    D, I = index.search(query_vec, k=1)
    db_match = meta[I[0][0]]['answer']
    
    # Generate AI Refinement
    prompt = f"Context: {db_match}\nQuestion: {query}\nExplain this advice simply for a farmer:"
    response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
    return db_match, response.text

# 4. USER INTERFACE
user_query = st.text_input("Ask a farming question (e.g., 'rice pests'):")

if user_query:
    with st.spinner("Searching..."):
        try:
            offline, online = get_advice(user_query)
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📍 KCC Database")
                st.info(offline)
            with col2:
                st.subheader("✨ AI Explanation")
                st.success(online)
        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
if st.button("Reset/Rebuild Database"):
    build_database()