
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import AnswerGenerator
from src.evaluation import RAGEvaluator


# --------------------------------------------------
# INITIALIZE COMPONENTS
# --------------------------------------------------

generator = EmbeddingGenerator()
store = VectorStore()

retriever = Retriever(generator, store)
answer_generator = AnswerGenerator()

evaluator = RAGEvaluator(
    client=answer_generator.client,
    model=answer_generator.model
)


# --------------------------------------------------
# TEST QUESTIONS
# --------------------------------------------------

test_questions = [
    "What programming languages does Dipti know?",

    "Which company did Dipti intern at?",

    "What projects has Dipti developed?",

    "What technologies are mentioned in her projects?",

    "What certifications does Dipti have?",

    "What is Dipti's educational qualification?"
]


# --------------------------------------------------
# STORE EVALUATION RESULTS
# --------------------------------------------------

all_results = []

faithfulness_scores = []
answer_relevance_scores = []
context_relevance_scores = []


# --------------------------------------------------
# RUN AUTOMATED EVALUATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("       DOCUMIND AI - MULTI QUESTION EVALUATION")
print("=" * 60)


for index, question in enumerate(test_questions, start=1):

    print(f"\n\nTEST {index}/{len(test_questions)}")
    print("-" * 60)

    print("QUESTION:", question)

    try:

        # Retrieve relevant chunks
        results = retriever.retrieve(
            question,
            top_k=5
        )

        if not results:
            print("No relevant context found.")
            continue

        # Generate answer
        answer = answer_generator.generate_answer(
            question,
            results
        )

        # Evaluate retrieval
        retrieval_metrics = evaluator.evaluate_retrieval(
            results
        )

        # Evaluate generated answer
        answer_metrics = evaluator.evaluate_answer(
            question,
            answer,
            results
        )

        # Display answer
        print("\nGENERATED ANSWER:")
        print(answer)

        # Display retrieval metrics
        print("\nRETRIEVAL METRICS:")

        for key, value in retrieval_metrics.items():
            print(f"{key}: {value}")

        # Display answer quality
        print("\nANSWER QUALITY:")

        for key, value in answer_metrics.items():
            print(f"{key}: {value}")

        # Store scores
        faithfulness = answer_metrics.get("faithfulness")
        answer_relevance = answer_metrics.get("answer_relevance")
        context_relevance = answer_metrics.get("context_relevance")

        if isinstance(faithfulness, (int, float)):
            faithfulness_scores.append(faithfulness)

        if isinstance(answer_relevance, (int, float)):
            answer_relevance_scores.append(answer_relevance)

        if isinstance(context_relevance, (int, float)):
            context_relevance_scores.append(context_relevance)

        all_results.append({
            "question": question,
            "answer": answer,
            "retrieval_metrics": retrieval_metrics,
            "answer_metrics": answer_metrics
        })

    except Exception as error:

        print("\nERROR:", error)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

def calculate_average(scores):

    if not scores:
        return 0

    return sum(scores) / len(scores)


print("\n\n" + "=" * 60)
print("           FINAL EVALUATION SUMMARY")
print("=" * 60)

print(f"\nTotal Questions: {len(test_questions)}")
print(f"Successfully Evaluated: {len(all_results)}")
print(f"Failed or Skipped: {len(test_questions) - len(all_results)}")

print("\nAVERAGE RAG QUALITY SCORES")

print(
    f"Faithfulness: "
    f"{calculate_average(faithfulness_scores):.2f}/5"
)

print(
    f"Answer Relevance: "
    f"{calculate_average(answer_relevance_scores):.2f}/5"
)

print(
    f"Context Relevance: "
    f"{calculate_average(context_relevance_scores):.2f}/5"
)

print("\n" + "=" * 60)
print("         EVALUATION COMPLETED")
print("=" * 60)
