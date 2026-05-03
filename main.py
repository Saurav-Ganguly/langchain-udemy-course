import os

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve the API key
openrouter_key = os.getenv("OPENROUTER_API_KEY")
print(openrouter_key)
if not openrouter_key:
    print(
        "OPENROUTER_API_KEY is not setup. Please create a .env file in the root directory"
    )
    exit(1)


def main():
    print("Hello from langchain-course!")


if __name__ == "__main__":
    main()
