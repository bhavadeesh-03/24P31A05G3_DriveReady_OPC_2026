# -*- coding: utf-8 -*-
"""
Day 2 - Stationery Shop AI Assistant

Adapted from the Day 2 Colab lesson:
- Groq API through the OpenAI-compatible client
- System instructions
- Product dictionary and safe lookup
- Order data and JSON serialization
- Logging decorator
- Conversation history
- Interactive chat loop

Do not add real prices or stock levels unless the shop owner provides them.
"""

import json
import functools
import os

from openai import OpenAI, RateLimitError, APIConnectionError

MODEL = "openai/gpt-oss-120b"

# Product names are examples from the stationery shop.
# Prices and live stock are intentionally not included because they are unknown.
PRODUCTS = {
    "notebook": "school and office stationery",
    "pen": "school and office stationery",
    "pencil": "school and office stationery",
    "eraser": "school stationery",
    "ruler": "school stationery",
}

SYSTEM = f"""ROLE: You are the friendly assistant for a Stationery Shop.
FACTS: We sell stationery items such as notebooks, pens, pencils, erasers,
        rulers, and other school and office supplies.
        Product examples: {json.dumps(list(PRODUCTS.keys()))}
RULES: Do not invent prices, stock availability, or delivery times.
        If the answer is not in FACTS, say "I will check with the shop owner."
        Remember the customer's name and order during the chat.
FORMAT: Reply politely in under 60 words. Reply in English or Telugu,
        matching the customer when possible."""

# Set GROQ_API_KEY in your environment, or add it to Colab Secrets.
api_key = os.getenv("GROQ_API_KEY")
try:
    from google.colab import userdata
    api_key = api_key or userdata.get("GROQ_API_KEY")
except Exception:
    pass

if not api_key:
    raise RuntimeError(
        "Please set GROQ_API_KEY in your environment or add it to Google Colab Secrets."
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
)


def log_call(func):
    """Print a simple log message after a function call."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(f"[log] {func.__name__}{args} -> {result!r}")
        return result
    return wrapper


@log_call
def find_product(item: str) -> str:
    """Safely check whether an item is in the shop's example product list."""
    item = item.lower().strip()
    return PRODUCTS.get(item, "I will check with the shop owner.")


def make_order(name: str, item: str, qty: int) -> dict:
    """Create an order record; this does not submit an actual shop order."""
    return {
        "name": name.strip(),
        "item": item.lower().strip(),
        "qty": qty,
    }


def order_to_json(order: dict) -> str:
    """Convert an order dictionary to a JSON string."""
    return json.dumps(order, ensure_ascii=False)


history = [{"role": "system", "content": SYSTEM}]
MAX_TURNS = 8


def chat(user_text: str) -> str:
    """Send a message with recent conversation history and return the reply."""
    history.append({"role": "user", "content": user_text})
    recent_messages = [history[0]] + history[1:][-MAX_TURNS:]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=recent_messages,
            temperature=0.2,
        )
        reply = response.choices[0].message.content or ""
    except RateLimitError:
        reply = "The service is busy. Please try again in a minute."
    except APIConnectionError:
        reply = "I cannot reach the service right now. Please try again shortly."

    history.append({"role": "assistant", "content": reply})
    return reply


if __name__ == "__main__":
    print("Stationery Shop Assistant")
    print("Type 'bye', 'exit', or 'quit' to stop.")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in ("bye", "exit", "quit"):
            print("Bot: Thank you for visiting our stationery shop!")
            break
