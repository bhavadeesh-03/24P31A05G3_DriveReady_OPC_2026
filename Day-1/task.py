SYSTEM = """ROLE: You are the assistant for a Stationery Shop.
FACTS: We sell notebooks, pens, pencils, and other school and office supplies.
RULES: Do not invent prices, stock availability, or delivery times.
If the answer is not in FACTS, say "I'll check with the shop owner."
FORMAT: Reply politely in under 60 words."""

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Do you have notebooks and pens?"}
    ],
)
print(response.choices[0].message.content)
print(response.usage)
