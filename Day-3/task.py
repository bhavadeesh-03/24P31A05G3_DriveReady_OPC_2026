# -*- coding: utf-8 -*-
"""
Day 3 - Stationery Shop AI Assistant

Based on the Day 3 section of the supplied Colab notebook:
- ChatPromptTemplate
- MessagesPlaceholder for conversation history
- StrOutputParser
- LangChain chain composition
- Simple CSV-based response tests
"""

import csv
import os
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

MODEL = "openai/gpt-oss-120b"

SYSTEM = """ROLE: You are the friendly assistant for a Stationery Shop.
FACTS: We sell notebooks, pens, pencils, erasers, rulers, and other school
        and office supplies.
RULES: Do not invent prices, stock availability, or delivery times.
        If information is not available, say "I will check with the shop owner."
        Use the conversation history to remember details shared in this chat.
FORMAT: Reply politely in under 60 words. Use English or Telugu matching
        the customer."""

# Get API key from environment or Google Colab Secrets.
api_key = os.getenv("GROQ_API_KEY")
try:
    from google.colab import userdata
    api_key = api_key or userdata.get("GROQ_API_KEY")
except Exception:
    pass

if not api_key:
    raise RuntimeError(
        "Please add GROQ_API_KEY to Colab Secrets or set it as an environment variable."
    )

os.environ["GROQ_API_KEY"] = api_key

llm = ChatGroq(model=MODEL, temperature=0.3)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

chain = prompt | llm | StrOutputParser()

# Store conversation messages in LangChain message format.
history = []


def ask(question: str) -> str:
    """Ask the stationery assistant and keep the conversation history."""
    answer = chain.invoke({
        "history": history,
        "question": question,
    })

    history.extend([
        ("human", question),
        ("ai", answer),
    ])
    return answer


def run_tests(path: str = "test.csv") -> None:
    """Run simple checks from a CSV with question and must_include columns."""
    test_path = Path(path)
    if not test_path.exists():
        print(f"Test file not found: {test_path}")
        print("Create test.csv with columns: question,must_include")
        return

    with test_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        print("No test cases found.")
        return

    passed = 0
    for row in rows:
        question = row.get("question", "")
        expected = row.get("must_include", "")
        answer = chain.invoke({"history": [], "question": question})
        ok = expected.lower() in answer.lower()
        passed += int(ok)
        print("PASS" if ok else "FAIL", "|", question, "->", answer[:100])

    print(f"\n{passed}/{len(rows)} tests passed ({passed / len(rows):.0%})")


if __name__ == "__main__":
    print("Stationery Shop Assistant")
    print("Type 'exit' or 'bye' to stop.\n")

    while True:
        user_question = input("You: ").strip()
        if user_question.lower() in {"exit", "bye", "quit"}:
            print("Bot: Thank you for visiting our stationery shop!")
            break
        if user_question:
            print("Bot:", ask(user_question))

