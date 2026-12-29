
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever


generator = EmbeddingGenerator()
store = VectorStore()

retriever = Retriever(
    embedding_generator=generator,
    vector_store=store
)

questions = [
    "What programming languages does Dipti know?",
    "Where did Dipti complete her internship?",
    "Which company employed Dipti as an intern?",
    "What is Dipti's work experience?",
    "Explain the Warehouse Inventory Dashboard project.",
    "What certifications does Dipti have?",
    "What is Dipti's educational qualification?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    results = retriever.retrieve(
        question,
        top_k=5
    )

    if not results:
        print("No results found.")
        continue

    for index, result in enumerate(results, start=1):

        print(f"\nRESULT {index}")
        print("Section:", result["section"])
        print("RRF Score:", round(result["rrf_score"], 6))
        print("Final Score:", round(result["final_score"], 6))
        print("Distance:", result["distance"])
        print("Text:", result["text"][:250])
        print("Chunk ID:", result.get("id", "MISSING"))