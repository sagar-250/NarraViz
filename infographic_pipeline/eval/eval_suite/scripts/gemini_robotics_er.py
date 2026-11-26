"""Call Gemini Robotics-ER 1.6 via the Gemini API.

Usage:
    Put GEMINI_API_KEY=your-key-here in a .env file next to this script, then:
    python3 scripts/gemini_robotics_er.py path/to/image.jpg "your prompt here"
"""

import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-robotics-er-1.6-preview"


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Set the GEMINI_API_KEY environment variable before running this script.")

    if len(sys.argv) < 3:
        sys.exit("Usage: python3 scripts/gemini_robotics_er.py <image_path> <prompt>")

    image_path, prompt = sys.argv[1], sys.argv[2]

    client = genai.Client(api_key=api_key)

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(temperature=0.5),
    )

    print(response.text)


if __name__ == "__main__":
    main()
