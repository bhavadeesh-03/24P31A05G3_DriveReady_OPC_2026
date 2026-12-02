Day 2 -- Stationery Shop AI Assistant
A simple stationery-shop chatbot built with Python and the Groq API,
adapted from the Day 2 Colab lesson.
Features
- Uses the OpenAI-compatible Groq client.
- Guides responses with a system prompt.
- Keeps recent conversation history.
- Uses a product dictionary and safe lookup.
- Demonstrates order data, JSON serialization, and logging.
- Avoids inventing prices, stock, or delivery times.
Technologies
Python | Groq API | OpenAI Python SDK | Google Colab
Setup
1. Install the dependency:
   pip install openai
2. Set GROQ_API_KEY as an environment variable, or add it to Google
   Colab Secrets.
3. Run Day2_Stationery_Agent.py.
Learning Outcomes
Learned API integration, system prompting, dictionaries, functions,
JSON, decorators, conversation history, and error handling.
