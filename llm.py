import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def call_llm(prompt: str):

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.3
    }

    try:

        response = requests.post(
            url,
            headers=headers,
            json=payload
        )

        data = response.json()

        # Check API errors
        if "choices" not in data:
            print("\n===== GROQ ERROR =====")
            print(data)
            print("======================\n")

            raise Exception(f"Groq API Error: {data}")

        content = data["choices"][0]["message"]["content"]

        # Cleaner logs
        print("\n===== LLM OUTPUT =====")
        print(content)
        print("======================\n")

        return content

    except Exception as e:

        print("\n===== LLM EXCEPTION =====")
        print(str(e))
        print("=========================\n")

        return '{"error": "LLM failed"}'