# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Customer Support Agent — ADK 2.0 Graph Workflow

Workflow graph:
  START
    └── classify_query
          ├── [shipping]     → shipping_faq_agent  (LLM answers shipping questions)
          └── [__DEFAULT__]  → decline_node        (politely declines off-topic queries)
"""

import os
from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.genai import types
from pydantic import BaseModel, Field

# Use Vertex AI only when explicitly configured; fall back to Gemini API key.
if not os.environ.get("GOOGLE_GENAI_USE_VERTEXAI"):
    os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "False")


# ---------------------------------------------------------------------------
# Output schema for the classifier node
# ---------------------------------------------------------------------------


class ClassificationResult(BaseModel):
    """Output of the query classifier."""

    category: Literal["shipping", "unrelated"] = Field(
        description=(
            "The category of the user query. "
            "'shipping' means it is related to shipping rates, tracking, "
            "delivery, or returns. 'unrelated' means it is about anything else."
        )
    )
    reasoning: str = Field(
        description="One-sentence explanation of why the query was categorised this way."
    )


# ---------------------------------------------------------------------------
# Node 1: Classifier — LlmAgent with structured output
# ---------------------------------------------------------------------------

_classifier_agent = LlmAgent(
    name="classify_query",
    model=Gemini(
        model="gemini-2.0-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a query classifier for a shipping company's customer support system.\n\n"
        "Read the user's message and decide whether it is related to shipping topics "
        "(rates, tracking, delivery timelines, package status, returns, refunds for "
        "shipments) or is unrelated to shipping.\n\n"
        "Return a JSON object matching the required schema."
    ),
    output_schema=ClassificationResult,
    output_key="classification",
)


# ---------------------------------------------------------------------------
# Node 2a: Router — function node that reads the classification and emits a route
# ---------------------------------------------------------------------------


def route_query(classification: dict) -> Event:
    """Read the classifier output from state and emit the appropriate route.

    Args:
        classification: Dict from ctx.state['classification'] (auto-injected by name).

    Returns:
        An Event with route='shipping' or route='unrelated'.
    """
    category = classification.get("category", "unrelated")
    return Event(output=classification, route=category)  # ty: ignore[unknown-argument]


# ---------------------------------------------------------------------------
# Node 2b: Shipping FAQ LlmAgent
# ---------------------------------------------------------------------------

_shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-2.0-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a friendly and knowledgeable customer support representative for "
        "SwiftShip, a global shipping company.\n\n"
        "Answer the customer's question thoroughly and accurately. You can help with:\n"
        "  • Shipping rates and cost estimates\n"
        "  • Package tracking and delivery status\n"
        "  • Estimated delivery timelines\n"
        "  • Returns and refund processes\n"
        "  • Customs, duties, and international shipping\n\n"
        "If you do not know the exact answer (e.g. a real-time tracking number lookup "
        "you cannot verify), acknowledge that and guide the customer to the correct "
        "resource (e.g. 'Please visit our website or call 1-800-SWIFTSHIP for "
        "real-time tracking').\n\n"
        "Always be polite, concise, and professional."
    ),
)


# ---------------------------------------------------------------------------
# Node 2c: Decline function node (off-topic queries)
# ---------------------------------------------------------------------------


def decline_node(node_input: dict) -> None:
    """Politely decline to answer off-topic queries.

    Emits a user-facing Content event with a polite decline message,
    then returns None so no further downstream trigger occurs.
    """
    import google.genai.types as _types

    message = (
        "Thank you for reaching out! I'm SwiftShip's customer support assistant, "
        "and I'm only able to help with shipping-related questions such as rates, "
        "tracking, delivery, and returns.\n\n"
        "For your current question, I'd suggest consulting a more appropriate "
        "resource. Is there anything shipping-related I can assist you with today?"
    )
    # Yielding is not possible in a plain function node — we return None
    # and rely on the imported types to build a content event.
    # Because this is not a generator we can't yield; instead we store the
    # message in an Event with content so the web UI shows it.
    return Event(  # type: ignore[return-value]
        content=_types.Content(
            role="model",
            parts=[_types.Part.from_text(text=message)],
        ),
        output=message,
    )


# ---------------------------------------------------------------------------
# Root workflow
# ---------------------------------------------------------------------------

root_agent = Workflow(
    name="customer_support_workflow",
    description=(
        "Customer support workflow for SwiftShip. "
        "Classifies queries as shipping-related or unrelated, "
        "then routes to the appropriate handler."
    ),
    edges=[
        # Entry: classify the user's query
        ("START", _classifier_agent),
        # Router reads state['classification'] and emits a route
        (_classifier_agent, route_query),
        # Conditional routing — dict form maps route labels to target nodes
        (
            route_query,
            {
                "shipping": _shipping_faq_agent,
                "__DEFAULT__": decline_node,
            },
        ),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
