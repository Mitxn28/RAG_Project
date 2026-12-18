import os
import pypdf
import ollama
import chromadb

# 1. Read the document
file_path = r"documents/personal_profile_reflection_10_pages.pdf"

full_pages = []
full_text = ""

reader = pypdf.PdfReader(file_path)


for page in reader.pages:
    
    text = page.extract_text()

    full_pages.append(text)

print(len(full_pages))

for page in full_pages:

    full_text += page

print(len(full_text))

print("Document loaded successfully!")


# 2. Split text into chunks
def split_text(text, chunk_size=500, overlap=100):

    # total chucks
    chunks = []

    # intial start
    start = 0

    while start < len(text):

        # start 0 chunksize 500 -> 500, 900, 1300
        end = start + chunk_size
        
        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

chunks = split_text(full_text, 500, 100)

print("Total chunks:", len(chunks))

# 3. Generate embeddings
response = ollama.embed(
    model="nomic-embed-text:latest",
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