"""Embeddings: qwen3-embedding-0.6b on Cloudflare Workers AI, the same setup as DADA2.

The embedding model is held fixed across every condition. It turns stored facts and the booking
request into vectors so the retriever can rank facts by similarity.
"""
import math
import os

import requests

MODEL = "@cf/qwen/qwen3-embedding-0.6b"
BATCH = 100


class CloudflareEmbeddings:
    def __init__(self):
        token = os.getenv("CLOUDFLARE_API_TOKEN")
        if not token:
            raise RuntimeError("Embeddings need CLOUDFLARE_API_TOKEN in .env. See example.env.")
        self.headers = {"Authorization": f"Bearer {token}"}
        account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        if not account:
            r = requests.get("https://api.cloudflare.com/client/v4/accounts", headers=self.headers, timeout=30).json()
            account = r["result"][0]["id"]
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}"

    def embed_documents(self, texts):
        out = []
        for start in range(0, len(texts), BATCH):
            r = requests.post(self.url, headers=self.headers, json={"text": texts[start:start + BATCH]},
                              timeout=120).json()
            if not r.get("success"):
                raise RuntimeError(f"Cloudflare embeddings refused: {r.get('errors')}")
            out.extend(r["result"]["data"])
        return out

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
