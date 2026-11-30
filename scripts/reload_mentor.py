"""Замена статьи учителя в knowledge_memory БЕЗ потери исторических событий.

Удаляет только чанки с source, начинающимся на 'mentor_article_', затем
загружает новый файл статьи. historical_events остаются нетронутыми.

Запуск:
    docker compose exec bot python -m scripts.reload_mentor
"""
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import (
    FieldCondition, Filter, MatchText, PointStruct,
)

from config import settings
from core.rag_memory import _embed, _init_collection, client


def _clean_text(text: str) -> str:
    text = re.sub(r'\(\s*Click\s*\)', '', text, flags=re.IGNORECASE)
    text = text.replace('\u200b', '')
    text = re.sub(r'\|\s*(На графике|График|Визуализация).*?\n', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _delete_old_mentor_chunks() -> int:
    """Удаляет чанки, у которых source начинается на 'mentor_article_'."""
    try:
        records, _ = client.scroll(
            collection_name=settings.QDRANT_KNOWLEDGE_COLLECTION,
            limit=10000,
            with_payload=True,
        )
    except Exception as e:
        print(f"Ошибка чтения коллекции: {e}")
        return 0
    to_delete = []
    for rec in records:
        source = (rec.payload or {}).get("source", "")
        if source.startswith("mentor_article_"):
            to_delete.append(rec.id)
    if to_delete:
        client.delete(
            collection_name=settings.QDRANT_KNOWLEDGE_COLLECTION,
            points_selector=to_delete,
        )
    return len(to_delete)


def main() -> None:
    print("=" * 60)
    print("Замена статьи учителя (исторические события сохраняются)")
    print("=" * 60)

    _init_collection(settings.QDRANT_KNOWLEDGE_COLLECTION)

    if not os.path.exists(settings.MENTOR_ARTICLE_FILE):
        print(f"Ошибка: файл {settings.MENTOR_ARTICLE_FILE} не найден.")
        return

    # 1. Удаляем старые чанки
    deleted = _delete_old_mentor_chunks()
    print(f"Удалено старых чанков: {deleted}")

    # 2. Грузим новый файл
    with open(settings.MENTOR_ARTICLE_FILE, "r", encoding="utf-8") as f:
        raw = f.read()
    text = _clean_text(raw)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_text(text)
    print(f"Нарезано новых чанков: {len(chunks)}")

    # ID от 1 (наставник) — но если старые были 1..43, а новых больше —
    # конфликта не будет, т.к. старые уже удалены.
    points = []
    for i, chunk in enumerate(chunks):
        vector = _embed(chunk)
        points.append(
            PointStruct(
                id=i + 1,
                vector=vector,
                payload={
                    "source": "mentor_article_2026-11-27",
                    "text": chunk,
                    "date": "2026-11-27",
                    "type": "mentor_insight",
                },
            )
        )

    print("Загрузка в Qdrant...")
    for i in range(0, len(points), 20):
        client.upsert(
            collection_name=settings.QDRANT_KNOWLEDGE_COLLECTION,
            points=points[i: i + 20],
        )

    # Проверка
    info = client.get_collection(settings.QDRANT_KNOWLEDGE_COLLECTION)
    print(f"Готово. Точек в knowledge_memory: {info.points_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()