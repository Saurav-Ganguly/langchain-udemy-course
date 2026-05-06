import os
import requests
from langchain_core.embeddings import Embeddings


class OpenRouterEmbeddings(Embeddings):
    """Custom embeddings using OpenRouter API."""

    def __init__(self, model: str = "nvidia/llama-nemotron-embed-vl-1b-v2:free"):
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.api_url = "https://openrouter.ai/api/v1/embeddings"

    def embed_documents(self, texts):
        """Embed a list of documents."""
        embeddings = []
        for text in texts:
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.model, "input": text},
            )
            response.raise_for_status()
            embedding = response.json()["data"][0]["embedding"]
            # Convert to float (OpenRouter may return ints)
            embedding = [float(x) for x in embedding]
            embeddings.append(embedding)
        return embeddings

    def embed_query(self, text):
        """Embed a single query."""
        response = requests.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": text},
        )
        response.raise_for_status()
        embedding = response.json()["data"][0]["embedding"]
        # Convert to float (OpenRouter may return ints)
        return [float(x) for x in embedding]
