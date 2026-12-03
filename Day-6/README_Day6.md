# Day 6 -- Stationery Shop AI Assistant 🛍️

Day 6 adds an intent-based workflow to the stationery chatbot using
structured output and LangGraph. Customer messages are classified and
routed to a specialist FAQ agent, order agent, or general response.

### Features

-   Classifies messages as `order`, `faq`, or `other`.
-   Uses Pydantic structured output for intent classification.
-   Builds a LangGraph workflow with conditional routing.
-   Uses separate agents for FAQ questions and order requests.
-   Searches a ChromaDB stationery FAQ knowledge base.
-   Records confirmed order requests in a local CSV file as pending shop
    confirmation.
-   Can stream workflow updates for debugging.

### Technologies

Python \| LangChain \| LangChain-Groq \| Groq API \| Pydantic \|
LangGraph \| ChromaDB

### Setup

Install dependencies:

``` bash
pip install -U langchain langchain-groq langgraph chromadb pydantic typing-extensions
```

Set `GROQ_API_KEY` as an environment variable or add it to Google Colab
Secrets. Run:

``` bash
python Day6_Stationery_Agent.py
```

### Workflow

1.  Receive the customer's message.
2.  Classify the intent as order, FAQ, or other.
3.  Route the message to the corresponding specialist agent.
4.  Generate and return the response.

### Important Notes

Prices, live stock, shop timings, and delivery details are not
configured. Order requests are written to `stationery_orders.csv` only
after the customer confirms the details; they remain pending shop
confirmation.

### Learning Outcomes

Learned structured intent classification, Pydantic models, LangGraph
state, nodes, conditional edges, specialist agents, and workflow
streaming.

### Author

Bhavadeesh Garikipati

[GitHub](https://github.com/garikipatisravani)
