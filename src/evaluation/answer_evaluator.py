
import os
import json
import re

from dotenv import load_dotenv
from google import genai

load_dotenv()


class AnswerEvaluator:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in .env file"
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = "gemini-3.5-flash-lite"

    def evaluate_faithfulness(self, answer, context):

        # 1. Validate answer

        if not answer or not answer.strip():
            return {
                "score": 0.0,
                "reason": "Generated answer is empty."
            }

        # 2. Validate context

        if not context:
            return {
                "score": 0.0,
                "reason": "No context available for evaluation."
            }

        # 3. Prepare context

        context_text = "\n\n".join(
            item.get("text", "")
            for item in context
            if item.get("text", "").strip()
        )

        if not context_text.strip():
            return {
                "score": 0.0,
                "reason": "No usable context available."
            }

        # 4. Build evaluation prompt

        prompt = f"""
You are an expert evaluator for a RAG system.

Evaluate whether the generated answer is
supported by the provided document context.

DOCUMENT CONTEXT:
{context_text}

GENERATED ANSWER:
{answer}

EVALUATION RULES:

1. Check every factual claim in the answer.
2. Claims must be supported by the context.
3. Do not use external knowledge.
4. Ignore source citation text when evaluating claims.
5. Give a score between 0.0 and 1.0.
6. Do not assume unsupported information is correct.

SCORING:

1.0 = All factual claims are supported.
0.5 = Some claims are supported, others are not.
0.0 = No factual claims are supported.

Return ONLY valid JSON:

{{
    "score": 0.0,
    "reason": "Brief explanation"
}}
"""

        try:

            # 5. Generate evaluation

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            if not response or not response.text:
                raise ValueError(
                    "Empty evaluation response."
                )

            raw_response = response.text.strip()

            # 6. Remove Markdown JSON code fences

            raw_response = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw_response,
                flags=re.IGNORECASE
            ).strip()

            # 7. Extract JSON object

            match = re.search(
                r"\{.*\}",
                raw_response,
                re.DOTALL
            )

            if not match:
                raise ValueError(
                    "Gemini did not return valid JSON."
                )

            result = json.loads(match.group())

            # 8. Validate evaluation result

            score = float(result["score"])

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    "Score must be between 0 and 1."
                )

            reason = str(
                result.get("reason", "")
            )

            return {
                "score": score,
                "reason": reason
            }

        except Exception as e:

            return {
                "score": None,
                "reason": f"Evaluation failed: {str(e)}"
            }

    def evaluate_answer_relevance(self, question, answer):

        # 1. Validate question

        if not question or not question.strip():
            return {
                "score": 0.0,
                "reason": "Question is empty."
            }

        # 2. Validate answer

        if not answer or not answer.strip():
            return {
                "score": 0.0,
                "reason": "Generated answer is empty."
            }

        # 3. Build evaluation prompt

        prompt = f"""
You are an expert evaluator for a RAG system.

Your task is to evaluate how relevant the
generated answer is to the user's question.

USER QUESTION:
{question}

GENERATED ANSWER:
{answer}

EVALUATION RULES:

1. Check whether the answer directly addresses
   the user's question.
2. Evaluate relevance, not factual correctness.
3. Do not reward answers containing unrelated information.
4. Do not use external knowledge.
5. Give a score between 0.0 and 1.0.

SCORING:

1.0 = Answer directly addresses the question.
0.5 = Answer is partially relevant.
0.0 = Answer does not address the question.

Return ONLY valid JSON:

{{
    "score": 0.0,
    "reason": "Brief explanation"
}}
"""

        try:

            # 4. Generate evaluation

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            if not response or not response.text:
                raise ValueError(
                    "Empty evaluation response."
                )

            raw_response = response.text.strip()

            # 5. Remove Markdown JSON code fences

            raw_response = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw_response,
                flags=re.IGNORECASE
            ).strip()

            # 6. Extract JSON object

            match = re.search(
                r"\{.*\}",
                raw_response,
                re.DOTALL
            )

            if not match:
                raise ValueError(
                    "Gemini did not return valid JSON."
                )

            result = json.loads(match.group())

            # 7. Validate score

            score = float(result["score"])

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    "Score must be between 0 and 1."
                )

            return {
                "score": score,
                "reason": str(
                    result.get("reason", "")
                )
            }

        except Exception as e:

            return {
                "score": None,
                "reason": f"Evaluation failed: {str(e)}"
            }

    def evaluate_context_relevance(self, question, context):

        # 1. Validate question

        if not question or not question.strip():
            return {
                "score": 0.0,
                "reason": "Question is empty."
            }

        # 2. Validate context

        if not context:
            return {
                "score": 0.0,
                "reason": "No context available."
            }

        # 3. Prepare context

        context_text = "\n\n".join(
            item.get("text", "")
            for item in context
            if item.get("text", "").strip()
        )

        if not context_text.strip():
            return {
                "score": 0.0,
                "reason": "No usable context available."
            }

        # 4. Build evaluation prompt

        prompt = f"""
You are an expert evaluator for a RAG system.

Evaluate how relevant the retrieved document
context is to the user's question.

USER QUESTION:
{question}

RETRIEVED DOCUMENT CONTEXT:
{context_text}

EVALUATION RULES:

1. Check whether the retrieved context contains
   information useful for answering the question.
2. Evaluate relevance, not answer correctness.
3. Do not use external knowledge.
4. Ignore unrelated information.
5. Give a score between 0.0 and 1.0.

SCORING:

1.0 = Context is highly relevant.
0.5 = Context is partially relevant.
0.0 = Context is completely irrelevant.

Return ONLY valid JSON:

{{
    "score": 0.0,
    "reason": "Brief explanation"
}}
"""

        try:

            # 5. Generate evaluation

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            if not response or not response.text:
                raise ValueError(
                    "Empty evaluation response."
                )

            raw_response = response.text.strip()

            # 6. Remove Markdown JSON code fences

            raw_response = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw_response,
                flags=re.IGNORECASE
            ).strip()

            # 7. Extract JSON object

            match = re.search(
                r"\{.*\}",
                raw_response,
                re.DOTALL
            )

            if not match:
                raise ValueError(
                    "Gemini did not return valid JSON."
                )

            result = json.loads(match.group())

            # 8. Validate score

            score = float(result["score"])

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    "Score must be between 0 and 1."
                )

            return {
                "score": score,
                "reason": str(
                    result.get("reason", "")
                )
            }

        except Exception as e:

            return {
                "score": None,
                "reason": f"Evaluation failed: {str(e)}"
            }
