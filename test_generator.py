
from src.generator import AnswerGenerator

# Initialize Gemini
generator = AnswerGenerator()

# Test question
question = "What is Artificial Intelligence?"

# Sample document context
context = [
    {
        "filename": "test.pdf",
        "page": 1,
        "text": "Artificial Intelligence is a field of computer science "
                "that focuses on creating machines capable of performing "
                "tasks that normally require human intelligence."
    }
]

# Generate answer
answer = generator.generate_answer(
    question,
    context
)

print("\nGemini Answer:\n")
print(answer)
