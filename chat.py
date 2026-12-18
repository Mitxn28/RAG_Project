import ollama
import chromadb

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="company_documents"
)

print("RAG Chatbot is ready!")
print("Type 'exit' to stop.")

# 2. Ask questions
while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    # 3. Generate question embedding
    response = ollama.embed(
        model="nomic-embed-text",
        input=question
    )

    query_embedding = response["embeddings"][0]

    # 4. Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=2
    )

    context = "\n".join(results["documents"][0])

    # 5. Send context to LLM
    prompt = f"""
    Answer the question using only the context below.

    If the answer is not available, say:
    I don't know based on the provided document.

    Context:
    {context}

    Question:
    {question}
    """

    answer = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAI:", answer["message"]["content"])