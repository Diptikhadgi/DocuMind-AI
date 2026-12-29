
import json
import re


class RAGEvaluator:

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def evaluate_retrieval(self, retrieved_context):

        if not retrieved_context:
            return {
                "retrieved_chunks": 0,
                "unique_sections": 0,
                "source_files": [],
                "average_score": 0.0
            }

        sections = set()
        files = set()
        scores = []

        for item in retrieved_context:

            sections.add(item.get("section", "GENERAL"))
            files.add(item.get("filename", "Unknown"))

            score = item.get("final_score")

            if score is not None:
                scores.append(float(score))

        return {
            "retrieved_chunks": len(retrieved_context),
            "unique_sections": len(sections),
            "source_files": sorted(files),
            "average_score": round(
                sum(scores) / len(scores), 6
            ) if scores else 0.0
        }

    def evaluate_answer(self, question, answer, context):

        if not answer or not context:
            return {
                "faithfulness": 0,
                "answer_relevance": 0,
                "context_relevance": 0,
                "reason": "Missing answer or context"
            }

        context_text = "\n\n".join(
            item.get("text", "")
            for item in context
        )

        prompt = f"""
You are an independent RAG evaluation system.

Evaluate the generated answer using ONLY the
provided question, answer and document context.

QUESTION:
{question}

DOCUMENT CONTEXT:
{context_text}

GENERATED ANSWER:
{answer}

Evaluate these three metrics:

1. Faithfulness:
Are the factual claims in the answer supported
by the provided context?

2. Answer Relevance:
Does the answer directly address the question?

3. Context Relevance:
Are the retrieved context passages relevant
to answering the question?

Give each score an integer from 0 to 5.

Scoring:
0 = Completely incorrect or irrelevant
1 = Very poor
2 = Poor
3 = Partially satisfactory
4 = Good
5 = Excellent

Return ONLY valid JSON in this format:

{{
    "faithfulness": 0,
    "answer_relevance": 0,
    "context_relevance": 0,
    "reason": "Brief explanation"
}}
"""

        try:

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            if not response or not response.text:
                raise ValueError("Empty evaluation response")

            raw = response.text.strip()

            # Remove optional Markdown code fences
            raw = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw,
                flags=re.IGNORECASE
            ).strip()

            result = json.loads(raw)

            required = [
                "faithfulness",
                "answer_relevance",
                "context_relevance"
            ]

            for key in required:

                value = result.get(key)

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value <= 5
                ):
                    raise ValueError(
                        f"Invalid evaluation score: {key}"
                    )

            return result

        except Exception as error:

            return {
                "error": str(error),
                "status": "Evaluation failed"
            }
