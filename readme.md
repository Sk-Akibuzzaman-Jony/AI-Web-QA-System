**AI Web QA System**

This project allows users to provide URLs of articles or web pages, process the content using LangChain, store it in a FAISS vector database, and then ask questions interactively through a Streamlit web interface. The system uses HuggingFace embeddings and the Groq LLM for generating answers with sources.

---

**Features:**

- Fetch content from multiple URLs.
- Split long documents into chunks for better embeddings.
- Store embeddings in a FAISS vector database (pickle file).
- Ask questions interactively through a Streamlit UI.
- Retrieve answers along with sources from the processed documents.

---

**Prerequisites:**

- Python 3.11+ recommended
- Internet connection (for fetching URLs and model downloads)
- Optional GPU for faster embedding computation

---

**1. Setup a Virtual Environment:**

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

---

**2. Install Dependencies:**

pip install -r requirements.txt

Required packages include:
- streamlit
- langchain
- langchain-huggingface
- langchain-community
- langchain-groq
- langchain-core
- transformers
- sentence-transformers
- torch
- faiss-cpu
- python-dotenv
- requests
- beautifulsoup4
- pickle5

---

**3. Setup Environment Variables:**

Create a `.env` file in the project root:

# .env
GROQ_API_KEY=your_groq_api_key_here

- **GROQ_API_KEY**: Get it from https://www.groq.com/ by creating an API key.
- The project uses `python-dotenv` to load these automatically.

---

**4. Run the Streamlit App:**

streamlit run app.py

- Open the URL displayed (usually http://localhost:8501)
- Step 1: Enter URLs and click **Process URLs**
- Step 2: Ask a question and click **Get Answer**

Vector DB is stored in `faiss_vector_store.pkl` and can be reused without re-processing URLs.

---

**5. Notes:**

- Streamlit spinners show loading progress.
- Sources are returned if available.
- Adjust `split_text` chunk size and overlap for large docs.
- To enable LangChain debugging:

from langchain.globals import set_verbose, set_debug
set_verbose(True)
set_debug(True)

- For GPU embeddings, replace `faiss-cpu` with `faiss-gpu`.

---

**6. License:**

MIT License © Sk-Akibuzzaman-Jony

---

**Super Compact Quick-Start (3–4 Commands)**

# 1. Setup venv and activate
python -m venv venv && \
# Windows: venv\Scripts\activate || macOS/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env file with your API key
echo "GROQ_API_KEY=your_groq_api_key_here" > .env

# 4. Run Streamlit app
streamlit run app.py
