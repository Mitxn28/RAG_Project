import os
import pypdf
import ollama
import chromadb

# 1. Read the document
file_path = r"C:\Users\mitxn\Downloads\naive_rag_project\documents\personal_profile_reflection_10_pages.pdf"

reader = pypdf.PdfReader(file_path)

full_text = []

for page in reader.pages:
    text = page.extract_text()

    full_text.append(text)


print("Document loaded successfully!")

# 2. Split text into chunks
def split_text(text, chunk_size=500, overlap=100):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

chunks = split_text(full_text)

print("Total chunks:", len(chunks))

# 3. Generate embeddings
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]

print("Embeddings generated successfully!")

# 4. Store in ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="company_documents"
)

# Avoid duplicate IDs when running again
existing = collection.get()
if existing["ids"]:
    collection.delete(ids=existing["ids"])

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("Documents stored in ChromaDB!")
print("Ingestion completed successfully!")