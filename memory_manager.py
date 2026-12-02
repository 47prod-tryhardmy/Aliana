# memory_manager.py
"""
Автоматическое управление долгосрочной памятью Алианы.

Ответственность модуля:
- получать новые, ещё не обработанные сообщения;
- извлекать из них устойчивые факты и значимые события через DeepSeek;
- сохранять воспоминания в существующую SQLite-базу;
- не смешивать реальные сведения о пользователе и события мира Астерион;
- подбирать воспоминания и сводки для контекста генерации.

Модуль не создаёт собственное подключение к API: клиент и модель
передаются ему из ai_engine.py. Это исключает дублирование настроек API.
"""

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from memory import (
    get_connection,
    get_messages_since,
    get_memories,
    get_latest_summaries,
    save_memory,
    search_memories,
    mark_memories_accessed,
)

logger = logging.getLogger(__name__)

# Сколько новых сообщений максимум анализировать за один запрос.
EXTRACTION_BATCH_SIZE = 40

# Ограничение количества воспоминаний, извлекаемых за один вызов.
MAX_MEMORIES_PER_BATCH = 8

# Сколько воспоминаний передавать в контекст одного ответа.
DEFAULT_RETRIEVAL_LIMIT = 8

ALLOWED_MEMORY_TYPES = {
    "fact",
    "event",
    "preference",
    "promise",
    "relationship",
    "goal",
    "other",
}

ALLOWED_SCOPES = {"USER", "STORY", "ALIANA"}

# Слова, которые почти никогда не помогают искать воспоминания.
STOP_WORDS = {
    "это", "как", "что", "для", "или", "при", "над", "под",
    "его", "её", "ему", "мне", "меня", "мной", "тебе", "тебя",
    "твой", "твоя", "твое", "моя", "мой", "мое", "они", "она",
    "оно", "они", "быть", "был", "была", "были", "будет",
    "есть", "нет", "уже", "ещё", "еще", "только", "очень",
    "просто", "потом", "сейчас", "тогда", "здесь", "там",
    "этот", "эта", "эти", "того", "тому", "когда", "если",
    "потому", "чтобы", "может", "можно", "нужно", "хочу",
    "хотел", "хотела", "сказал", "сказала", "рассказал",
    "рассказала", "спросил", "спросила",
}

# Защита от одновременной обработки новых сообщений одного пользователя.
_user_locks: Dict[int, asyncio.Lock] = {}


def init_memory_manager() -> None:
    """
    Создаёт служебную таблицу менеджера памяти.

    Таблица хранит ID последнего обработанного сообщения для каждого
    пользователя. Существующие таблицы и данные не изменяются.
    """

    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_processing_state (
                user_id INTEGER PRIMARY KEY,
                last_processed_message_id INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    logger.info("Менеджер автоматической памяти инициализирован")


def _get_last_processed_id(user_id: int) -> int:
    with get_connection() as conn:
