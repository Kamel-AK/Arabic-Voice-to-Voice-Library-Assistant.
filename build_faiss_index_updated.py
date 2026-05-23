import json
import pickle
from pathlib import Path
from typing import Any, Iterable

import faiss
from sentence_transformers import SentenceTransformer


BOOKS_FILE = "books.json"
INDEX_FILE = "books.faiss"
METADATA_FILE = "books_metadata.pkl"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def normalize_list(value: Any) -> str:
    """Convert list/string/None values from JSON into clean searchable text."""
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def load_books(path: str | Path) -> list[dict[str, Any]]:
    """
    Load books from JSON.

    Supports either:
    1. A root list: [{...}, {...}]
    2. A root object containing a books/items/data key.
    """
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        books = payload
    elif isinstance(payload, dict):
        books = payload.get("books") or payload.get("items") or payload.get("data")
    else:
        books = None

    if not isinstance(books, list):
        raise ValueError("books.json must be a list of book objects or an object with a books/items/data list.")

    cleaned_books: list[dict[str, Any]] = []
    for item in books:
        if isinstance(item, dict):
            cleaned_books.append(item)

    if not cleaned_books:
        raise ValueError("No valid book objects found in books.json.")

    return cleaned_books


def book_to_text(book: dict[str, Any]) -> str:
    """
    Convert one object from your actual books.json schema into searchable text.

    Your JSON fields include:
    id, title, author, category, sub_category, age_group, language,
    summary, keywords, mood, location, availability.
    """
    book_id = normalize_list(book.get("id"))
    title = normalize_list(book.get("title"))
    author = normalize_list(book.get("author"))
    category = normalize_list(book.get("category"))
    sub_category = normalize_list(book.get("sub_category"))
    age_group = normalize_list(book.get("age_group"))
    language = normalize_list(book.get("language"))
    summary = normalize_list(book.get("summary"))
    keywords = normalize_list(book.get("keywords"))
    mood = normalize_list(book.get("mood"))
    location = normalize_list(book.get("location"))
    availability = normalize_list(book.get("availability"))

    # Arabic + English labels help both Arabic and English queries.
    return f"""
معرّف الكتاب / Book ID: {book_id}
العنوان / Title: {title}
المؤلف / Author: {author}
التصنيف / Category: {category}
التصنيف الفرعي / Subcategory: {sub_category}
الفئة العمرية / Age group: {age_group}
اللغة / Language: {language}
الملخص / Summary: {summary}
الكلمات المفتاحية / Keywords: {keywords}
المزاج / Mood: {mood}
الموقع / Location: {location}
التوفر / Availability: {availability}
""".strip()


def main() -> None:
    print(f"Loading {BOOKS_FILE}...")
    books = load_books(BOOKS_FILE)
    print(f"Loaded {len(books)} books.")

    texts = [book_to_text(book) for book in books]

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Creating embeddings for all books...")
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")

    dimension = embeddings.shape[1]
    print(f"Embedding dimension: {dimension}")

    print("Creating FAISS index...")
    # Inner product + normalized embeddings = cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    print("Adding embeddings to FAISS...")
    index.add(embeddings)

    print(f"Saving FAISS index to {INDEX_FILE}...")
    faiss.write_index(index, INDEX_FILE)

    print(f"Saving metadata to {METADATA_FILE}...")
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(
            {
                "books": books,
                "texts": texts,
                "embedding_model": EMBEDDING_MODEL,
                "index_type": "IndexFlatIP",
                "normalized_embeddings": True,
            },
            f,
        )

    print("Done.")
    print(f"Created: {INDEX_FILE}")
    print(f"Created: {METADATA_FILE}")


if __name__ == "__main__":
    main()
