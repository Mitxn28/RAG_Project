import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="company_documents"
)

data = collection.get(
    include=["documents", "metadatas"]
)

print("Total documents:", len(data["ids"]))

for i, doc in enumerate(data["documents"]):
    print("\nChunk:", i + 1)
    print("Source:", data["metadatas"][i])
    print("Content:", doc[:300])