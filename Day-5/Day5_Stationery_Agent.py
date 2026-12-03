# -*- coding: utf-8 -*-
"""
Day 5 - Stationery Shop AI Assistant

Adapted from Day 5 of the supplied Agentic AI Colab notebook:
- Store FAQs in a ChromaDB vector database
- Retrieve relevant FAQ information using semantic search
- Expose FAQ search as a LangChain tool
- Use a LangChain agent with conversation memory
- Keep separate conversation memory for each customer thread
"""

import os
import chromadb

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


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

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
)


# -------------------- 2. Stationery Shop FAQ knowledge base --------------------
# Only include facts confirmed by the project brief.
# Unknown policies are deliberately not guessed.

FAQS = {
    "products": (
        "The stationery shop sells notebooks, pens, pencils, and other "
        "school and office supplies."
    ),
    "prices": (
        "Product prices have not been provided. The assistant must ask the "
        "shop owner to confirm prices."
    ),
    "stock": (
        "Live stock availability has not been provided. The assistant must "
        "ask the shop owner to confirm whether an item is in stock."
    ),
    "delivery": (
        "Delivery areas, charges, and delivery times have not been provided. "
        "The assistant must ask the shop owner for delivery details."
    ),
    "orders": (
        "The shop's order placement, cancellation, and payment policies have "
        "not been provided. The assistant must ask the shop owner."
    ),
    "opening_hours": (
        "The shop's opening hours have not been provided. The assistant must "
        "ask the shop owner to confirm them."
    ),
}

# Create an in-memory ChromaDB collection and add FAQ documents.
chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(
    name="stationery_shop_faq"
)

faq_collection.upsert(
    ids=list(FAQS.keys()),
    documents=list(FAQS.values()),
)

print(f"{faq_collection.count()} stationery FAQ entries stored.")


# -------------------- 3. Create FAQ retrieval tool --------------------

@tool
def search_faq(question: str) -> str:
    """Search the stationery shop FAQ knowledge base for product,
    price, stock, delivery, order, payment, cancellation, or opening-hour
    information. Use this for shop policy and information questions.
    """
    results = faq_collection.query(
        query_texts=[question],
        n_results=3,
    )

    documents = results.get("documents", [[]])[0]
    if not documents:
        return "I will check with the shop owner."

    return "\n".join(documents)


# -------------------- 4. Create agent with conversation memory --------------------

SYSTEM = """ROLE: You are a friendly assistant for a Stationery Shop.
FACTS: The shop sells notebooks, pens, pencils, and other school and office supplies.
RULES:
- For questions about shop information or policies, use search_faq.
- Answer only with information returned by the FAQ search.
- Do not invent prices, stock availability, delivery charges, delivery times,
  payment rules, cancellation rules, or opening hours.
- If the information is missing or unclear, say:
  "I will check with the shop owner."
- Be polite and concise, under 60 words.
- Reply in English or Telugu, matching the customer where possible."""

memory = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[search_faq],
    system_prompt=SYSTEM,
    checkpointer=memory,
)


# -------------------- 5. Chat with customer-specific memory --------------------

def chat(thread_id: str, message: str) -> str:
    """Chat with the assistant using a separate memory thread per customer."""
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config,
        )
        return result["messages"][-1].content
    except Exception as error:
        print("Agent error:", error)
        return "Sorry, I am having trouble right now. Please try again."


if __name__ == "__main__":
    print("\nStationery Shop AI Assistant")
    print("Enter a customer/thread ID to keep that customer's chat history.")
    print("Type 'exit' as the message to stop.\n")

    customer_id = input("Customer ID: ").strip() or "customer_1"

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() in {"exit", "bye", "quit"}:
            print("Bot: Thank you for contacting our stationery shop!")
            break

        if user_message:
            print("Bot:", chat(customer_id, user_message))
