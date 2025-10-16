from langchain.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
import pickle
from langchain_core.documents import Document
from langchain.chains import RetrievalQAWithSourcesChain
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.globals import set_verbose, set_debug

set_verbose(True)
set_debug(True)

load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0, max_retries=3)

def get_web_data(urls: list[str]):
    loader = UnstructuredURLLoader(
    urls=urls,
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/117.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }

    )
    docs = loader.load()
    doc_dict = [
        {"page_content": doc.page_content, "source": doc.metadata.get("source", "")}
        for doc in docs
    ]
    return doc_dict

def split_text(documents: list[dict]):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=800,
        chunk_overlap=100,
    )
    split_docs = []
    for doc in documents:
        splits = text_splitter.split_text(doc["page_content"])
        for i, split in enumerate(splits):
            split_docs.append({
                "page_content": split,
                "source": f"{doc['source']}"
            })
    return split_docs

def store_in_vector_db(split_docs: list[dict]):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    documents = [
        Document(page_content=doc["page_content"], metadata={"source": doc["source"]})
        for doc in split_docs
    ]
    vector_store = FAISS.from_documents(documents, embeddings)
    file_path = "faiss_vector_store.pkl"
    with open(file_path, "wb") as f:
        pickle.dump(vector_store, f)
    return vector_store

def search_vector_db_and_give_ans(query: str):
    saved_vector_store_path = "faiss_vector_store.pkl"
    saved_vector_store = None
    with open(saved_vector_store_path, "rb") as f:
        saved_vector_store = pickle.load(f)
    if not saved_vector_store:
        raise ValueError("Vector store is not loaded properly.")
    chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=saved_vector_store.as_retriever())
    result = chain({"question": query})
    return result