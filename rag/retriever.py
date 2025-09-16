# rag/retriever.py
# comando para compilar python -c "from rag.retriever import criar_index; criar_index()"


import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from rag.embedding import load_bge_embeddings

DIR = "documentos-dados/conceitos"
INDEX_PATH = "faiss_index"

def carregar_arquivos_txt():
    documentos = []
    for nome in os.listdir(DIR):
        if nome.endswith(".txt"):
            path = os.path.join(DIR, nome)
            loader = TextLoader(path, encoding="utf-8")
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = nome
            documentos.extend(docs)
    return documentos

def criar_index():
    docs = carregar_arquivos_txt()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    chunks = [doc for doc in chunks if doc.page_content.strip() != ""]

    embeddings = load_bge_embeddings()
    index = FAISS.from_documents(chunks, embeddings)
    index.save_local(INDEX_PATH)
    print(f"✅ Index FAISS salvo em: {INDEX_PATH}")

def carregar_index():
    embeddings = load_bge_embeddings()
    return FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
