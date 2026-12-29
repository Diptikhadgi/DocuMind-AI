
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

generator = EmbeddingGenerator()
store = VectorStore()

chunks = [
    {
        "text": "Employees receive 20 days of annual leave.",
        "page": 1,
        "chunk": 1
    },
    {
        "text": "The company provides health insurance.",
        "page": 2,
        "chunk": 2
    },
    {
        "text": "Employees can work remotely on Fridays.",
        "page": 3,
        "chunk": 3
    }
]

texts = [chunk["text"] for chunk in chunks]

embeddings = generator.generate_embeddings(texts)

store.add_documents(chunks, embeddings)

question = "How many annual leave days are provided?"

query_embedding = generator.generate_embeddings([question])[0]

results = store.search(query_embedding, top_k=2)

print("\nSearch Results:")

for text, metadata in zip(
    results["documents"][0],
    results["metadatas"][0]
):
    print("\nDocument:", text)
    print("Page:", metadata["page"])
