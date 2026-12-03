# Day 4 -- Stationery Shop AI Agent 🛍️

An AI-powered stationery shop assistant that uses LangChain tools and
Google Sheets to answer customer questions and save confirmed orders.

### Features

-   Connects to the Groq LLM using LangChain.
-   Uses structured order details with Pydantic.
-   Provides tools for product-price lookup and shop-hour lookup.
-   Saves confirmed customer orders to Google Sheets.
-   Maintains conversation history during the chat.
-   Does not invent unknown prices or opening hours.

### Technologies

Python \| LangChain \| LangChain-Groq \| Groq API \| Pydantic \| gspread
\| Google Sheets \| Google Colab

### Setup

Install the required packages in Google Colab:

``` bash
pip install -q langchain langchain-groq gspread
```

Add `GROQ_API_KEY` to Google Colab Secrets and enable notebook access to
it. Run the notebook/script in Colab, then authorize Google account
access when prompted so the assistant can create or open the
`Stationery Shop Orders` spreadsheet.

### Important Configuration

The product prices and shop opening hours are intentionally left
unconfigured. Add verified values to `PRODUCT_PRICES` and `SHOP_HOURS`
in the Python file only after receiving them from the shop owner.

### Learning Outcomes

Learned Google Sheets integration, structured data validation with
Pydantic, LangChain tool creation, AI agent tool calling, and
conversation history.

### Author

Bhavadeesh Garikipati

[GitHub](https://github.com/garikipatisravani)
