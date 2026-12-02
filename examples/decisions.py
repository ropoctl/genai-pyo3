"""Decision models — System One (Jev) and OpenAI Decisions.

Set ``TYPESAFE_API_KEY`` for Jev (default) or ``OPENAI_API_KEY`` with
``DECISION_ADAPTER=openai`` for OpenAI's ``/v1/decisions`` endpoint.
"""

from __future__ import annotations

import asyncio
import os

from genai_pyo3 import (
    ChoiceAnswer,
    DecisionClient,
    DecisionQuestion,
    DecisionRequest,
    NoulAnswer,
    ScoreAnswer,
)


async def main() -> None:
    adapter = os.environ.get("DECISION_ADAPTER", "jev")
    client = DecisionClient.builder().adapter_kind(adapter).build()

    request = (
        DecisionRequest("My account was double-billed for April and export fails in Safari.")
        .with_question(
            "urgent",
            DecisionQuestion.noul(
                "Does this require immediate attention?",
                true_criteria="Billing error or blocked workflow",
                false_criteria="General question or feature request",
            ),
        )
        .with_question(
            "team",
            DecisionQuestion.choice(
                "Which team should handle this ticket?",
                {"billing": "Charges, refunds, invoices", "support": "Product bugs"},
            ),
        )
        .with_question(
            "severity",
            DecisionQuestion.score(
                "How severe is the issue?",
                levels=["Cosmetic", "Workaround available", "Fully blocked"],
            ),
        )
    )

    response = await client.adecide(request)
    print(f"model={response.model} input_tokens={response.input_tokens} cost={response.cost}")

    for key, answer in response.answers.items():
        if isinstance(answer, NoulAnswer):
            print(f"  {key}: p={answer.probability:.3f}")
        elif isinstance(answer, ChoiceAnswer):
            print(f"  {key}: choice={answer.choice} conf={answer.confidence:.3f}")
        elif isinstance(answer, ScoreAnswer):
            print(f"  {key}: score={answer.score:.3f} conf={answer.confidence:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
