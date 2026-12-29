
from src.evaluation.answer_evaluator import AnswerEvaluator


evaluator = AnswerEvaluator()

question = "What programming languages does Dipti know?"

answers = [
    "Dipti knows Python, Java and JavaScript.",
    "Dipti completed her internship at ABC Technologies.",
    "Dipti is a Computer Engineering graduate."
]

for index, answer in enumerate(answers, start=1):

    print(f"\nTest {index}")
    print("Question:", question)
    print("Answer:", answer)

    result = evaluator.evaluate_answer_relevance(
        question=question,
        answer=answer
    )

    print("Answer Relevance Score:", result["score"])
    print("Reason:", result["reason"])
