
import os
import requests

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric
)
from deepeval.models import OllamaModel
from deepeval.evaluate import DisplayConfig


# -----------------------------------------
# 1. Configuration
# -----------------------------------------

os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "300"

OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"


# -----------------------------------------
# 2. Generate chatbot response using Ollama
# -----------------------------------------

def get_ollama_response(question, context):

    system_prompt = """
    You are an e-commerce customer support assistant.

    Answer the customer's question using only the
    information provided in the context.

    Do not invent information.
    If the answer is unavailable, say so clearly.
    Keep your answer clear and concise.
    """

    user_prompt = f"""
    Context:
    {context}

    Customer Question:
    {question}

    Provide your answer.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["message"]["content"].strip()


# -----------------------------------------
# 3. Test Data
# -----------------------------------------

test_data = [

    {
        "input": "Where can I track my laptop order?",

        "expected_output": (
            "Visit the My Orders section to track "
            "your laptop delivery."
        ),

        "retrieval_context": [
            "Customers can track their orders "
            "through the My Orders section."
        ]
    },

    {
        "input": "I received a damaged product. What should I do?",

        "expected_output": (
            "You can request a replacement through "
            "the My Orders section."
        ),

        "retrieval_context": [
            "Customers can request a replacement "
            "for damaged products through My Orders."
        ]
    },

    {
        "input": "Can I cancel my order?",

        "expected_output": (
            "Check cancellation eligibility in "
            "the My Orders section."
        ),

        "retrieval_context": [
            "Order cancellation is available only "
            "for eligible orders through My Orders."
        ]
    },

    {
        "input": "When will I receive my refund?",

        "expected_output": (
            "Refund timelines depend on the "
            "payment method. Check your refund status."
        ),

        "retrieval_context": [
            "Refund processing times vary depending "
            "on the payment method used."
        ]
    }
]


# -----------------------------------------
# 4. Generate Actual Outputs Dynamically
# -----------------------------------------

test_cases = []

for index, data in enumerate(test_data, start=1):

    question = data["input"]

    context = "\n".join(data["retrieval_context"])

    print(f"\nGenerating response for Test Case {index}")
    print("Question:", question)

    # Get response from Ollama
    actual_output = get_ollama_response(
        question,
        context
    )

    print("Ollama Response:", actual_output)

    # Create DeepEval test case
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=data["expected_output"],
        retrieval_context=data["retrieval_context"]
    )

    test_cases.append(test_case)


# -----------------------------------------
# 5. Configure Ollama as Evaluation Judge
# -----------------------------------------

ollama_judge = OllamaModel(
    model=MODEL_NAME,
    base_url=OLLAMA_URL,
    temperature=0
)


answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7,
    model=ollama_judge,
    include_reason=True
)

faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model=ollama_judge,
    include_reason=True
)

metrics = [
    answer_relevancy,
    faithfulness
]


# -----------------------------------------
# 6. Configure Evaluation Report
# -----------------------------------------

display_config = DisplayConfig(
    file_type="html",
    file_output_dir="./reports",
    results_folder="./evals",
    print_results=True
)


# -----------------------------------------
# 7. Execute DeepEval
# -----------------------------------------

if __name__ == "__main__":

    print("\nStarting DeepEval evaluation...")

    evaluate(
        test_cases=test_cases,
        metrics=metrics,
        display_config=display_config
    )

    print("\nEvaluation completed!")
    print("Check reports folder for HTML report.")
    print("Check evals folder for JSON results.")
