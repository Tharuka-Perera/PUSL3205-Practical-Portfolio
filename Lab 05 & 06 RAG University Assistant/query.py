"""Retrieve English handbook chunks with the same Ollama embedding model."""
from __future__ import annotations

import argparse
import os

import chromadb
import requests

from day05.University_AI_Assistant.ingest import ollama_embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question in English (Sinhala/Tamil evaluation comes next)")
    parser.add_argument("--db", default="data/chroma")
    parser.add_argument("--collection", default="university_handbook_en")
    parser.add_argument("--model", default=os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b"))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=args.db)
    collection = client.get_collection(args.collection)
    vector = ollama_embeddings([args.question], args.model, args.ollama_url)[0]
    result = collection.query(query_embeddings=[vector], n_results=args.k)
    for rank, (document, metadata, distance) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0]), start=1
    ):
        print(f"\n[{rank}] {metadata['source']} — PDF page {metadata['page']} (distance {distance:.4f})")
        print(document)


if __name__ == "__main__":
    main()
