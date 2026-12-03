# -*- coding: utf-8 -*-
"""
Day 4 - Stationery Shop AI Assistant

Adapted from the Day 4 Colab lesson:
- Google Sheets integration with gspread
- Pydantic structured order data
- LangChain tools
- AI agent tool calling
- Conversation history

Run in Google Colab. Add GROQ_API_KEY to Colab Secrets.
Authenticate your Google account when prompted.
"""

import os
from typing import Literal

from google.colab import userdata, auth
from google.auth import default
import gspread

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from pydantic import BaseModel, Field


# -------------------- 1. Configure the Groq model --------------------

api_key = userdata.get("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("Add GROQ_API_KEY to Google Colab Secrets.")

os.environ["GROQ_API_KEY"] = api_key

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3,
)


# -------------------- 2. Connect to Google Sheets --------------------

auth.authenticate_user()
credentials, _ = default()
google_client = gspread.authorize(credentials)

SHEET_NAME = "Stationery Shop Orders"

try:
    spreadsheet = google_client.open(SHEET_NAME)
except gspread.SpreadsheetNotFound:
    spreadsheet = google_client.create(SHEET_NAME)

worksheet = spreadsheet.sheet1

if not worksheet.get_all_values():
    worksheet.append_row(["name", "item", "qty", "date", "total"])

print("Google Sheet ready:", spreadsheet.url)


# -------------------- 3. Stationery shop data --------------------

PRODUCTS = (
    "notebook",
    "pen",
    "pencil",
    "eraser",
    "ruler",
)

# Add real prices here only after confirming them with the shop owner.
PRODUCT_PRICES = {}

# Add actual opening hours here when the shop owner provides them.
SHOP_HOURS = {}


class Order(BaseModel):
    """Structured order details collected from a customer."""
    name: str = Field(description="Customer's first name")
    item: Literal["notebook", "pen", "pencil", "eraser", "ruler"] = Field(
        description="Stationery product"
    )
    qty: int = Field(description="Number of items", ge=1)
    date: str = Field(description="Requested order or pickup date")


# -------------------- 4. Define agent tools --------------------

@tool
def get_price(item: str, qty: int = 1) -> str:
    """Check the confirmed price for a stationery product and quantity."""
    normalized_item = item.lower().strip()

    if normalized_item not in PRODUCTS:
        return f"'{item}' is not in the product list. Available examples: {', '.join(PRODUCTS)}."

    price = PRODUCT_PRICES.get(normalized_item)
    if price is None:
        return "I will check with the shop owner for the current price."

    if qty < 1:
        return "Quantity must be at least 1."

    return f"{qty} x {normalized_item} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the stationery shop's opening hours for a weekday."""
    normalized_day = day.lower().strip()
    hours = SHOP_HOURS.get(normalized_day)

    if hours is None:
        return "I will check with the shop owner for the opening hours."

    return f"The shop is open {hours} on {normalized_day.title()}."


@tool
def log_order(name: str, item: str, qty: int, date: str) -> str:
    """Save an order to Google Sheets after the customer confirms it.

    Use only after collecting the customer's name, product, quantity,
    and requested date, and after the customer confirms the order.
    """
    try:
        order = Order(
            name=name.strip(),
            item=item.lower().strip(),
            qty=qty,
            date=date.strip(),
        )
    except Exception as error:
        return f"Could not save the order: {error}. Please check the details."

    unit_price = PRODUCT_PRICES.get(order.item)
    total = str(unit_price * order.qty) if unit_price is not None else "To be confirmed"

    try:
        worksheet.append_row([
            order.name,
            order.item,
            order.qty,
            order.date,
            total,
        ])
    except Exception:
        return "I could not save the order to Google Sheets. Please try again later."

    return (
        f"Order saved for {order.name}: {order.qty} {order.item}(s), "
        f"requested date {order.date}. Total: "
        f"{'Rs ' + total if total != 'To be confirmed' else total}."
    )


# -------------------- 5. Create the stationery shop agent --------------------

SYSTEM = """ROLE: You are a friendly customer and order assistant for a Stationery Shop.
FACTS: The shop sells notebooks, pens, pencils, erasers, rulers, and other
school and office supplies.
RULES:
- Always use get_price for product prices; never invent prices.
- Always use is_open for opening hours; never guess timings.
- Before log_order, collect the customer's name, product, quantity, and requested date.
- Ask for missing details and obtain confirmation before saving an order.
- If a price or other fact is unknown, say "I will check with the shop owner."
- Do not claim an order was saved unless the tool confirms it.
FORMAT: Be polite and concise, under 60 words. Match the customer's English
or Telugu where possible."""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order],
    system_prompt=SYSTEM,
)


# -------------------- 6. Chat with conversation history --------------------

history = []


def chat(message: str) -> str:
    """Send a message to the agent and retain the conversation history."""
    global history

    try:
        result = agent.invoke({
            "messages": history + [{"role": "user", "content": message}]
        })
        history = result["messages"]
        last_message = history[-1]
        return getattr(last_message, "content", str(last_message))
    except Exception as error:
        print("Agent error:", error)
        return "Sorry, I am having trouble right now. Please try again."


if __name__ == "__main__":
    print("Stationery Shop Assistant")
    print("Type 'exit' or 'bye' to stop.")
    print("Google Sheet:", spreadsheet.url)

    while True:
        user_message = input("\nYou: ").strip()

        if user_message.lower() in {"exit", "bye", "quit"}:
            print("Bot: Thank you for contacting our stationery shop!")
            break

        if user_message:
            print("Bot:", chat(user_message))
