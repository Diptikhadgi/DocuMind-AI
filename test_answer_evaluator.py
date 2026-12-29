
from src.evaluation.answer_evaluator import AnswerEvaluator

evaluator = AnswerEvaluator()

context = [
    {
        "text": """
        Dipti completed her internship at ABC Technologies.
        She worked there as a Software Developer Intern.
        """,
        "filename": "Dipti_Khadgi_Resume.pdf",
        "page": 1
    }
]

question = "Where did Dipti complete her internship?"

# Faithfulness tests
answers = [
    "Dipti completed her internship at ABC Technologies.",
    "Dipti completed her internship at ABC Technologies and worked there for 5 years.",
    "Dipti worked at Google as a Senior Manager."
]

print("\n========== FAITHFULNESS TESTS ==========")

for index, answer in enumerate(answers, start=1):
    result = evaluator.evaluate_faithfulness(
        answer=answer,
        context=context
    )

    print(f"\nTest {index}")
    print("Score:", result["score"])
    print("Reason:", result["reason"])

# Answer Relevance test
print("\n========== ANSWER RELEVANCE TEST ==========")

answer = "Dipti completed her internship at ABC Technologies."

result = evaluator.evaluate_answer_relevance(
    question=question,
    answer=answer
)

print("Score:", result["score"])
print("Reason:", result["reason"])

# Context Relevance test
print("\n========== CONTEXT RELEVANCE TEST ==========")

result = evaluator.evaluate_context_relevance(
    question=question,
    context=context
)

print("Score:", result["score"])
print("Reason:", result["reason"])
