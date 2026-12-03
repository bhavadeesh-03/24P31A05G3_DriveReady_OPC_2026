# Day 5 -- Stationery Shop AI Assistant 🛍️

Day 5 upgrades the stationery shop chatbot with a searchable FAQ
knowledge base using ChromaDB and conversation memory using LangGraph.

### Features

-   Stores stationery shop FAQs in a ChromaDB vector collection.
-   Retrieves relevant information using semantic search.
-   Exposes FAQ retrieval as a LangChain tool.
-   Uses a LangChain agent to answer customer questions.
-   Maintains separate conversation history for each customer thread.
-   Avoids making up prices, stock availability, delivery details, or
    shop policies.

### Technologies

Python \| LangChain \| LangChain-Groq \| Groq API \| ChromaDB \|
LangGraph

### Setup

Install the required packages:

``` bash
pip install -U langchain langchain-groq langgraph chromadb
```

Set `GROQ_API_KEY` as an environment variable or add it to Google Colab
Secrets. Then run:

``` bash
python Day5_Stationery_Agent.py
```

### Knowledge Base

The FAQ collection contains the known project facts: the shop sells
notebooks, pens, pencils, and other school and office supplies. Prices,
stock, delivery, payment, cancellation, and opening-hour details are not
specified, so the assistant is instructed to check with the shop owner.

### Learning Outcomes

Learned vector databases, FAQ retrieval, semantic search, LangChain
tools, agent creation, and conversation memory with thread IDs.

### Author

Bhavadeesh Garikipati

[GitHub](https://github.com/garikipatisravani)
