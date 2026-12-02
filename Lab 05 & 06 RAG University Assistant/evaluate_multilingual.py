"""Compare direct, translated, and fused retrieval against an English Chroma collection."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import chromadb
import requests


def embed(text: str, model: str, host: str) -> list[float]:
    response = requests.post(
        host.rstrip("/") + "/api/embed",
        json={"model": model, "input": [text]}, timeout=300,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def translate_to_english(question: str, language: str, model: str, host: str) -> str:
    language_names = {"si": "Sinhala", "ta": "Tamil", "en": "English"}
    prompt = (
        f"Faithfully translate this {language_names[language]} question about the NSBM university handbook into English. "
        "Do not answer or paraphrase it into a different question. Computer Science and Software Engineering "
        "are separate degree programmes; preserve which programme is named. Preserve the concepts internship, "
        "credits, final-year project, and module code. Keep module codes unchanged. Return only the translation.\n\n"
        f"{question}"
    )
    response = requests.post(
        host.rstrip("/") + "/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "stream": False, "options": {"temperature": 0}},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def retrieve(collection, text: str, embedding_model: str, host: str, k: int) -> list[dict]:
    vector = embed(text, embedding_model, host)
    result = collection.query(query_embeddings=[vector], n_results=k)
    return [
        {"id": doc_id, "text": doc, "meta": meta, "distance": distance}
        for doc_id, doc, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        )
    ]


def reciprocal_rank_fusion(*ranked_lists: list[dict], k: int, constant: int = 60) -> list[dict]:
    fused: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            key = item["id"]
            entry = fused.setdefault(key, {**item, "rrf_score": 0.0})
            entry["rrf_score"] += 1 / (constant + rank)
    return sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)[:k]


def evaluate_page(items: list[dict], expected_page: int) -> int | None:
    for rank, item in enumerate(items, start=1):
        if int(item["meta"].get("page", -1)) == expected_page:
            return rank
    return None


def evidence_found(items: list[dict], terms: list[str]) -> bool:
    text = " ".join(item["text"] for item in items).casefold()
    normalize = lambda value: re.sub(r"\s+", " ", value).strip().casefold()
    return all(normalize(term) in normalize(text) for term in terms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/chroma")
    parser.add_argument("--collection", default="university_handbook_en")
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).with_name("benchmark.json"))
    parser.add_argument("--embedding-model", default=os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b"))
    parser.add_argument("--translation-model", default=os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b"))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("multilingual_results.csv"))
    args = parser.parse_args()

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    collection = chromadb.PersistentClient(path=args.db).get_collection(args.collection)
    rows = []
    for item in benchmark["items"]:
        question = item["question"]
        model_english = question if item["language"] == "en" else translate_to_english(
            question, item["language"], args.translation_model, args.ollama_url
        )
        reference_english = item.get("reference_english", question)
        direct = retrieve(collection, question, args.embedding_model, args.ollama_url, args.k)
        translated = direct if item["language"] == "en" else retrieve(
            collection, model_english, args.embedding_model, args.ollama_url, args.k
        )
        fused = direct if item["language"] == "en" else reciprocal_rank_fusion(
            direct, translated, k=args.k
        )
        for method, ranked in (
            ("direct_multilingual", direct),
            ("translated_query", translated),
            ("native_plus_translation_rrf", fused),
        ):
            page_rank = evaluate_page(ranked, item["expected_page"])
            rows.append({
                "question_id": item["id"], "language": item["language"],
                "method": method, "question": question,
                "reference_english_question": reference_english if item["language"] != "en" else "",
                "model_english_translation": model_english if item["language"] != "en" else "",
                "expected_page": item["expected_page"],
                f"page_hit_at_{args.k}": page_rank is not None,
                "expected_page_rank": page_rank or "",
                f"evidence_hit_at_{args.k}": evidence_found(ranked, item["evidence_terms"]),
                "top_pages": ";".join(str(x["meta"].get("page", "")) for x in ranked),
                "top_chunk_ids": ";".join(x["id"] for x in ranked),
            })
        if item["language"] == "en":
            print(f"Completed {item['id']}")
        else:
            print(f"Completed {item['id']}: model translation={model_english}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} retrieval results to {args.output}")
    print("Page/evidence hits are retrieval indicators, not answer-generation accuracy.")


if __name__ == "__main__":
    main()
