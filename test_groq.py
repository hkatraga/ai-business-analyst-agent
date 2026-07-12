"""
Quick sanity check: confirms your Groq API key works and the
llama-3.3-70b-versatile model responds. Run this before building
anything else.
"""

import os
from openai import OpenAI  # Groq uses an OpenAI-compatible client

api_key = os.environ.get("GROQ_API_KEY")

if not api_key:
    raise SystemExit(
        "GROQ_API_KEY not found in environment. "
        "Set it in this terminal session before running this script."
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
)

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": "In one sentence, what makes SQL useful for business analysts?",
        }
    ],
    max_tokens=100,
)

print("SUCCESS — Groq responded:\n")
print(response.choices[0].message.content)
