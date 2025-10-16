# app.py
import streamlit as st
from agent import get_web_data, split_text, store_in_vector_db, search_vector_db_and_give_ans

st.set_page_config(page_title="AI Web QA", layout="wide")
st.title("🧠 AI Web QA System")

# --- Step 1: Input URLs ---
st.header("Step 1: Enter URLs to process")
urls_input = st.text_area(
    "Enter URLs (one per line)",
    placeholder="https://example.com/article1\nhttps://example.com/article2"
)

if st.button("Process URLs"):
    urls = [url.strip() for url in urls_input.split("\n") if url.strip()]
    if not urls:
        st.error("Please enter at least one valid URL.")
    else:
        with st.spinner("Fetching web data, splitting text, and storing in vector DB..."):
            try:
                # 1. Load documents
                documents = get_web_data(urls)

                # 2. Split documents into chunks
                split_docs = split_text(documents)

                # 3. Store in vector DB (pickle)
                vector_store = store_in_vector_db(split_docs)

                st.success(f"Processed {len(split_docs)} chunks and stored the vector DB successfully!")
            except Exception as e:
                st.error(f"Error processing URLs: {e}")

# --- Step 2: Ask Questions ---
st.header("Step 2: Ask a question about the processed URLs")
query = st.text_input("Enter your question here:")

if st.button("Get Answer"):
    if not query.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Searching vector DB and generating answer..."):
            try:
                results = search_vector_db_and_give_ans(query)

                # Display answer
                st.subheader("Answer")
                st.write(results.get("answer", "No answer found."))

                # Display sources
                
                sources = results.get("sources", "")
                if sources:
                    st.subheader("Sources")
                    st.write(sources)
            except Exception as e:
                st.error(f"Error fetching answer: {e}")
