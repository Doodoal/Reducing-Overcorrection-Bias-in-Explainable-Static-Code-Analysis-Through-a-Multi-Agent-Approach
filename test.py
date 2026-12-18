
import os
import asyncio
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load existing environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "No Gemini API key found. "
        "Expected GEMINI_API_KEY or GOOGLE_API_KEY in .env"
    )

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.1-flash-lite"
REPEATS = 5

PROMPT = """
Classify the following text into exactly one category:
positive, negative, or neutral.

Return only the category.

Text: The product arrived quickly and works exactly as expected.
"""


async def generate(index):
    print(f"Running call {index + 1}/{REPEATS}...")

    response = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL,
        contents=PROMPT,
        config=types.GenerateContentConfig(
            temperature=0,
            top_p=1.0,
            candidate_count=1,
        ),
    )

    return response.text.strip()


async def main():
    print(f"\nModel: {MODEL}")
    print("Temperature: 0")
    print(f"Identical requests: {REPEATS}\n")

    results = await asyncio.gather(
        *[generate(i) for i in range(REPEATS)],
        return_exceptions=True,
    )

    successful = []

    print("\n========== RESULTS ==========")

    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"Call {i + 1}: ERROR - {result}")
        else:
            successful.append(result)
            print(f"Call {i + 1}: {result!r}")

    print("\n========== CONSISTENCY ==========")

    if not successful:
        print("All requests failed.")
        return

    counts = {}
    for result in successful:
        counts[result] = counts.get(result, 0) + 1

    for answer, count in counts.items():
        print(f"{answer}: {count}/{len(successful)}")

    consistency = max(counts.values()) / len(successful) * 100

    print(f"\nMost common answer consistency: {consistency:.1f}%")
    print(f"Unique outputs: {len(counts)}")

    if len(counts) == 1:
        print("All successful calls returned identical text.")
    else:
        print("Output variation detected.")


if __name__ == "__main__":
    asyncio.run(main())
