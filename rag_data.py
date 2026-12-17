from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from api import gemini_api

documents_dir = Path("documents")

docs = []

# Загрузка документов
for file in documents_dir.iterdir():
    if file.suffix == ".pdf":
        loader = PyPDFLoader(str(file))
    elif file.suffix == ".docx":
        loader = Docx2txtLoader(str(file))
    elif file.suffix == ".txt":
        loader = TextLoader(str(file), encoding="utf-8")

    loaded_docs = loader.load()

    # Сохранение имени источника
    for doc in loaded_docs:
        doc.metadata["source"] = file.name

    docs.extend(loaded_docs)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)

all_splits = text_splitter.split_documents(docs)
print(f"Количество чанков: {len(all_splits)}")


embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=gemini_api,
)


vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory=str("chroma_db"),
)

# vector_store.reset_collection()     #очистка и пересоздание коллекции
# ids = vector_store.add_documents(all_splits)    #векторизация и сохранение чанков

# print(f"Сохранено чанков: {len(ids)}")

#пришлось поменять так как превысили лимит api...
#пришлось добавлять чанки небольшими партиями (batch) с паузой между ними

import time

vector_store.reset_collection()

batch_size = 50
ids = []

for i in range(0, len(all_splits), batch_size):
    batch = all_splits[i:i + batch_size]

    batch_ids = vector_store.add_documents(batch)
    ids.extend(batch_ids)

    print(f"Сохранено чанков: {len(ids)} из {len(all_splits)}")

    if i + batch_size < len(all_splits):
        print("Пауза 65 секунд...")
        time.sleep(65)

print(f"Всего сохранено чанков: {len(ids)}")
