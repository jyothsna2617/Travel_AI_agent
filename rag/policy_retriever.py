import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

POLICIES_DIR = "data/policies"
CHROMA_DIR = "chroma_db"

def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def build_or_load_vectorstore():
    embeddings = get_embeddings()
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    docs = []
    if not os.path.exists(POLICIES_DIR):
        os.makedirs(POLICIES_DIR)

    for filename in os.listdir(POLICIES_DIR):
        path = os.path.join(POLICIES_DIR, filename)
        if filename.endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        elif filename.endswith(".txt"):
            docs.extend(TextLoader(path).load())

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

def query_policies(question: str, k: int = 3) -> str:
    vectorstore = build_or_load_vectorstore()
    if not vectorstore:
        return "No policy documents found in data/policies/."
    results = vectorstore.similarity_search(question, k=k)
    return "\n\n".join(
        f"\n{doc.page_content}"
        for doc in results
    )

if __name__ == "__main__":
    print(query_policies("What is the refund policy for Flexible hotels?"))