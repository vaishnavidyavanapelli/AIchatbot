import string
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load and prepare FAQ dataset
# ----------------------------
@st.cache_data
def load_faqs():
    data = pd.read_csv("faq_dataset.csv")
    required_columns = {"question", "answer"}
    if not required_columns.issubset(data.columns):
        raise ValueError("faq_dataset.csv must contain 'question' and 'answer' columns.")
    data = data.dropna(subset=["question", "answer"]).copy()
    data["question"] = data["question"].astype(str)
    data["answer"] = data["answer"].astype(str)
    return data

# ----------------------------
# Text preprocessing
# ----------------------------
def preprocess(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

data = load_faqs()
data["processed_question"] = data["question"].apply(preprocess)

# TF-IDF converts FAQ questions into numerical vectors.
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
faq_vectors = vectorizer.fit_transform(data["processed_question"])

# ----------------------------
# Find the closest FAQ answer
# ----------------------------
def chatbot_response(user_question):
    cleaned_question = preprocess(user_question)

    if not cleaned_question:
        return "Please enter a question.", 0.0

    user_vector = vectorizer.transform([cleaned_question])
    scores = cosine_similarity(user_vector, faq_vectors)[0]

    best_index = scores.argmax()
    confidence = float(scores[best_index])

    # Tune this threshold after testing with your own FAQ dataset.
    if confidence < 0.15:
        return (
            "Sorry, I couldn't find a relevant answer. "
            "Please rephrase your question or contact the college help desk.",
            confidence,
        )

    return data.iloc[best_index]["answer"], confidence

# ----------------------------
# Streamlit chat interface
# ----------------------------
st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓")
st.title("🎓 College FAQ Chatbot")
st.write("Ask a question about admissions, courses, fees, timings, hostel facilities, exams or placements.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I'm the College FAQ Chatbot. How can I help you today?",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    answer, confidence = chatbot_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    st.rerun()

with st.sidebar:
    st.header("About this project")
    st.write("This chatbot uses text preprocessing, TF-IDF vectorization and cosine similarity to retrieve the closest FAQ answer.")
    st.caption(f"Loaded FAQs: {len(data)}")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()
