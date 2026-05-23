import pickle
from pathlib import Path
from typing import Any

import faiss
from sentence_transformers import SentenceTransformer


INDEX_FILE = "books.faiss"
METADATA_FILE = "books_metadata.pkl"
DEFAULT_TOP_K = 5


def normalize_list(value: Any) -> str:
    """Convert list/string/None values from JSON into clean printable text."""
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def print_book(rank: int, book: dict[str, Any], score: float) -> None:
    print(f"\n{rank}. {normalize_list(book.get('title')) or 'No title'}")
    print(f"ID: {normalize_list(book.get('id')) or 'Unknown'}")
    print(f"Author: {normalize_list(book.get('author')) or 'Unknown'}")
    print(f"Category: {normalize_list(book.get('category'))}")
    print(f"Sub-category: {normalize_list(book.get('sub_category'))}")
    print(f"Age group: {normalize_list(book.get('age_group'))}")
    print(f"Language: {normalize_list(book.get('language'))}")
    print(f"Availability: {normalize_list(book.get('availability'))}")
    print(f"Location: {normalize_list(book.get('location'))}")

    summary = normalize_list(book.get("summary"))
    if summary:
        print(f"Summary: {summary}")

    keywords = normalize_list(book.get("keywords"))
    if keywords:
        print(f"Keywords: {keywords}")

    mood = normalize_list(book.get("mood"))
    if mood:
        print(f"Mood: {mood}")

    print(f"Score: {score:.3f}")


def main() -> None:
    if not Path(INDEX_FILE).exists() or not Path(METADATA_FILE).exists():
        raise FileNotFoundError(
            "Missing books.faiss or books_metadata.pkl. Run build_faiss_index.py first."
        )

    print("Loading FAISS index...")
    index = faiss.read_index(INDEX_FILE)

    print("Loading metadata...")
    with open(METADATA_FILE, "rb") as f:
        data = pickle.load(f)

    books = data["books"]
    embedding_model = data.get(
        "embedding_model",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    print(f"Loading embedding model: {embedding_model}")
    model = SentenceTransformer(embedding_model)

    print("\nType your query in Arabic or English. Examples:")
    print("- أريد كتاب عن ريادة الأعمال")
    print("- كتب عن الفضاء والفلك")
    print("- كتاب متوفر في رف رقم 3")
    print("- English learning books")
    print("Type exit or quit to stop.")

    while True:
        query = input("\nWhat kind of book do you want? ").strip()

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        top_k = min(DEFAULT_TOP_K, len(books))
        scores, indices = index.search(query_embedding, top_k)

        print("\nBest matches:")

        found = False
        for rank, idx in enumerate(indices[0], start=1):
            if idx < 0 or idx >= len(books):
                continue
            found = True
            print_book(rank, books[idx], float(scores[0][rank - 1]))

        if not found:
            print("No matches found.")


if __name__ == "__main__":
    main()
