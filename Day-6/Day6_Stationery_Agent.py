# -*- coding: utf-8 -*-
"""
Day 6 - Stationery Shop AI Assistant

Adapted from Day 6 of the Agentic AI Colab notebook:
- Structured intent classification with Pydantic
- LangGraph StateGraph workflow
- Conditional routing for order, FAQ, and other messages
- Separate FAQ and order agents
- Streaming graph updates for observing workflow steps
"""

import os
import csv
from pathlib import Path
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
import chromadb


# -------------------- 1. Configure Groq --------------------

api_key = os.getenv("GROQ_API_KEY")
try:
    from google.colab import userdata
    api_key = api_key or userdata.get("GROQ_API_KEY")
except Exception:
    pass

if not api_key:
    raise RuntimeError(
        "Set GROQ_API_KEY as an environment variable or add it to Google Colab Secrets."
    )

os.environ["GROQ_API_KEY"] = api_key

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)


# -------------------- 2. Define structured intent --------------------

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = customer wants to place or discuss an order; "
            "faq = asks about products, prices, stock, delivery, timings, or policies; "
            "other = greetings or unrelated messages"
        )
    )

classifier = llm.with_structured_output(Intent)


# -------------------- 3. Stationery shop FAQ knowledge base --------------------

FAQS = {
    "products": (
        "The stationery shop sells notebooks, pens, pencils, erasers, rulers, "
        "and other school and office supplies."
    ),
    "prices": (
        "Product prices have not been provided. Ask the shop owner to confirm prices."
    ),
    "stock": (
        "Live stock availability has not been provided. Ask the shop owner to confirm stock."
    ),
    "delivery": (
        "Delivery areas, charges, and delivery times have not been provided. "
        "Ask the shop owner for delivery details."
    ),
    "timings": (
        "Shop opening hours have not been provided. Ask the shop owner to confirm timings."
    ),
    "policies": (
        "Payment, cancellation, and return policies have not been provided. "
        "Ask the shop owner to confirm the policies."
    ),
}

chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection("stationery_shop_day6_faq")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


# -------------------- 4. Define tools for the specialist agents --------------------

@tool
def search_faq(question: str) -> str:
    """Search the stationery shop FAQ for products, stock, delivery, timings,
    prices, and shop policies."""
    results = faq_collection.query(query_texts=[question], n_results=3)
    docs = results.get("documents", [[]])[0]
    return "\n".join(docs) if docs else "I will check with the shop owner."


@tool
def get_price(item: str) -> str:
    """Check a stationery item's price. No confirmed prices are currently configured."""
    return "I will check with the shop owner for the current price."


@tool
def is_open(day: str) -> str:
    """Check the shop's opening hours. No confirmed opening hours are configured."""
    return "I will check with the shop owner for the opening hours."


ORDER_FILE = Path("stationery_orders.csv")


@tool
def log_order(name: str, item: str, quantity: int, requested_date: str) -> str:
    """Save an order request after the customer has provided all details
    and explicitly confirmed the request. This records a request, not a
    confirmation of stock, price, payment, or fulfillment."""
    allowed_items = {"notebook", "pen", "pencil", "eraser", "ruler"}
    normalized_item = item.lower().strip()

    if normalized_item not in allowed_items:
        return "That item is not in the configured product list. Please check with the shop owner."
    if quantity < 1:
        return "Quantity must be at least 1."

    file_exists = ORDER_FILE.exists()
    with ORDER_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["name", "item", "quantity", "requested_date", "status"])
        writer.writerow([name.strip(), normalized_item, quantity, requested_date.strip(), "Pending shop confirmation"])

    return (
        f"Your order request has been recorded for shop confirmation: "
        f"{quantity} {normalized_item}(s), requested date {requested_date}. "
        "Price, stock, and fulfillment are not yet confirmed."
    )


# -------------------- 5. Create separate FAQ and order agents --------------------

FAQ_PROMPT = """You are the helpful assistant for a Stationery Shop.
Use search_faq for questions about products, prices, stock, delivery, timings,
and policies. Use get_price for price questions and is_open for opening-hour
questions. Never guess. If information is unknown, say
'I will check with the shop owner.' Keep replies under 50 words."""

ORDER_PROMPT = """You handle order requests for a Stationery Shop.
The shop sells notebooks, pens, pencils, erasers, and rulers.
Collect the customer's name, item, quantity, and requested date.
Ask for missing details. Before calling log_order, summarize the details
and obtain explicit customer confirmation. Never invent prices or stock.
Explain that the request is pending shop confirmation. Keep replies concise."""

faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT,
)

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT,
)


# -------------------- 6. Define LangGraph state and workflow --------------------

class StationeryState(TypedDict):
    message: str
    intent: str
    reply: str


def classify(state: StationeryState) -> dict:
    """Classify the customer's message as order, FAQ, or other."""
    result = classifier.invoke(state["message"])
    return {"intent": result.intent}


def ask_agent(agent, message: str) -> str:
    result = agent.invoke({
        "messages": [{"role": "user", "content": message}]
    })
    return result["messages"][-1].content


def answer_faq(state: StationeryState) -> dict:
    return {"reply": ask_agent(faq_agent, state["message"])}


def take_order(state: StationeryState) -> dict:
    return {"reply": ask_agent(order_agent, state["message"])}


def handle_other(state: StationeryState) -> dict:
    return {
        "reply": (
            "Hello! Welcome to our stationery shop. I can help with "
            "products, prices, availability, delivery, and order requests."
        )
    }


def route(state: StationeryState) -> str:
    return state["intent"]


builder = StateGraph(StationeryState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", handle_other)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {
        "order": "order",
        "faq": "faq",
        "other": "other",
    },
)
builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()


# -------------------- 7. Run the assistant --------------------

def handle(message: str, show_steps: bool = False) -> str:
    """Run the graph for one customer message."""
    initial_state = {
        "message": message,
        "intent": "",
        "reply": "",
    }

    if show_steps:
        for update in graph.stream(initial_state, stream_mode="updates"):
            print("Workflow step:", update)

    result = graph.invoke(initial_state)
    return result["reply"]


if __name__ == "__main__":
    print("Stationery Shop AI Assistant")
    print("Type 'exit', 'bye', or 'quit' to stop.\n")

    while True:
        customer_message = input("You: ").strip()

        if customer_message.lower() in {"exit", "bye", "quit"}:
            print("Bot: Thank you for contacting our stationery shop!")
            break

        if customer_message:
            print("Bot:", handle(customer_message))
