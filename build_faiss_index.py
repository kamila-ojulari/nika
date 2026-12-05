"""Rebuild the FAISS index from the LASU Markdown knowledge base."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "knowledge_base" / "knowledge_base"
FAISS_INDEX_PATH = PROJECT_ROOT / "faiss_index"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY before rebuilding the index.")
    if not KNOWLEDGE_BASE_PATH.is_dir():
        raise FileNotFoundError("The LASU knowledge_base/knowledge_base folder was not found.")

    loader = DirectoryLoader(
        str(KNOWLEDGE_BASE_PATH),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(FAISS_INDEX_PATH))
    print(f"FAISS index rebuilt from {len(documents)} documents ({len(chunks)} chunks).")


if __name__ == "__main__":
    main()
