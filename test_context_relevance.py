
from src.evaluation.answer_evaluator import AnswerEvaluator


evaluator = AnswerEvaluator()

question = "What programming languages does Dipti know?"

# Test 1: Relevant context
context_1 = [
    {
        "text": "Dipti knows Python, Java and JavaScript."
    }
]

# Test 2: Irrelevant context
context_2 = [
    {
        "text": "Dipti completed her internship at ABC Technologies."
    }
]

# Test 3: Mixed context
context_3 = [
    {
        "text": "Dipti knows Python and Java."
    },
    {
        "text": "Dipti completed her internship at ABC Technologies."
    }
]

contexts = [
    context_1,
    context_2,
    context_3
]

for index, context in enumerate(contexts, start=1):

    print(f"\nTest {index}")
    print("Question:", question)

    result = evaluator.evaluate_context_relevance(
        question=question,
        context=context
    )

    print("Context Relevance Score:", result["score"])
    print("Reason:", result["reason"])
