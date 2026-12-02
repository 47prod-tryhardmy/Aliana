
# memory.py

import os
import re
import sqlite3
import logging

from pathlib import Path
from typing import List, Dict, Optional
from contextlib import contextmanager


logger = logging.getLogger(__name__)


# ============================================================
# ПУТЬ К БАЗЕ ДАННЫХ
# ============================================================

def get_db_path() -> Path:
    """
    Получение актуального пути к базе данных.

    DATA_DIR читается при вызове функции, а не при импорте
    модуля. Это позволяет корректно загружать переменные
    окружения из .env в main.py.
    """

    data_dir = os.environ.get("DATA_DIR", "/app/data")

    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)

    return path / "memory.db"


# ============================================================
# ПОДКЛЮЧЕНИЕ К SQLITE
# ============================================================

@contextmanager
def get_connection():
    """Безопасное подключение к базе данных."""

    conn = sqlite3.connect(
        str(get_db_path()),
        timeout=30
    )

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Ошибка работы с базой данных")
        raise

    finally:
        conn.close()


# ============================================================
# ИНИЦИАЛИЗАЦИЯ БАЗЫ ДАННЫХ
# ============================================================

def init_db():
    """
    Создание таблиц и индексов.

    Существующие таблицы не удаляются.
    Старые данные сохраняются.
    """

    with get_connection() as conn:

        # История переписки
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Индексы истории
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_id
            ON messages(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_user_id_id
            ON messages(user_id, id)
        """)

        # Настройки пользователей
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY,
                long_mode BOOLEAN DEFAULT 0
            )
        """)

        # ====================================================
        # ДОЛГОСРОЧНЫЕ ВОСПОМИНАНИЯ
        # ====================================================

        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                memory_type TEXT NOT NULL DEFAULT 'fact',

                content TEXT NOT NULL,

                importance INTEGER NOT NULL DEFAULT 3
                    CHECK(importance BETWEEN 1 AND 5),

                confidence REAL NOT NULL DEFAULT 1.0
                    CHECK(confidence BETWEEN 0 AND 1),

                event_at TEXT,

                source_message_id INTEGER,

                status TEXT NOT NULL DEFAULT 'active',

                access_count INTEGER NOT NULL DEFAULT 0,

                last_accessed_at TIMESTAMP,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY(source_message_id)
                    REFERENCES messages(id)
                    ON DELETE SET NULL
            )
        """)

        # Индексы долгосрочной памяти
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_user
            ON memories(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_importance
            ON memories(user_id, importance DESC)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_status
            ON memories(user_id, status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_event
            ON memories(user_id, event_at)
        """)

        # ====================================================
        # СЖАТЫЕ ИТОГИ ДИАЛОГОВ
        # ====================================================

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_summaries (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                summary TEXT NOT NULL,

                first_message_id INTEGER,

                last_message_id INTEGER,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_summaries_user
            ON conversation_summaries(user_id, id)
        """)

    logger.info("База данных памяти успешно инициализирована")


# ============================================================
# ИСТОРИЯ СООБЩЕНИЙ
# ============================================================

def save_message(
    user_id: int,
    role: str,
    content: str
) -> int:
    """Сохранение сообщения. Возвращает ID записи."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO messages (user_id, role, content)
            VALUES (?, ?, ?)
            """,
            (user_id, role, content)
        )

        return cursor.lastrowid


def get_context(
    user_id: int,
    max_messages: int = 20
) -> List[Dict[str, str]]:
    """Получение последних сообщений в правильном порядке."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, max_messages)
        )

        messages = cursor.fetchall()

    return [
        {"role": message[0], "content": message[1]}
        for message in reversed(messages)
    ]


def get_messages_since(
    user_id: int,
    after_id: int = 0,
    limit: int = 100
) -> List[Dict]:
    """Получение сообщений после указанного ID."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            SELECT id, role, content, created_at
            FROM messages
            WHERE user_id = ? AND id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (user_id, after_id, limit)
        )

        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]


# ============================================================
# ДОЛГОСРОЧНАЯ ПАМЯТЬ
# ============================================================

def save_memory(
    user_id: int,
    content: str,
    memory_type: str = "fact",
    importance: int = 3,
    confidence: float = 1.0,
    event_at: Optional[str] = None,
    source_message_id: Optional[int] = None
) -> int:
    """
    Сохранение долгосрочного воспоминания.

    memory_type:
        fact         - факт
        event        - событие
        preference   - предпочтение
        promise      - обещание
        relationship - отношения
        goal         - цель
        other        - другое
    """

    if not content or not content.strip():
        raise ValueError("Содержание воспоминания не может быть пустым")

    if not 1 <= importance <= 5:
        raise ValueError("importance должен быть от 1 до 5")

    if not 0 <= confidence <= 1:
        raise ValueError("confidence должен быть от 0 до 1")

    allowed_types = {
        "fact",
        "event",
        "preference",
        "promise",
        "relationship",
        "goal",
        "other"
    }

    if memory_type not in allowed_types:
        raise ValueError(f"Недопустимый тип памяти: {memory_type}")

    with get_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO memories (
                user_id,
                memory_type,
                content,
                importance,
                confidence,
                event_at,
                source_message_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                memory_type,
                content.strip(),
                importance,
                confidence,
                event_at,
                source_message_id
            )
        )

        return cursor.lastrowid


def get_memories(
    user_id: int,
    limit: int = 20,
    memory_type: Optional[str] = None
) -> List[Dict]:
    """Получение активных воспоминаний пользователя."""

    with get_connection() as conn:

        if memory_type:

            cursor = conn.execute(
                """
                SELECT
                    id,
                    memory_type,
                    content,
                    importance,
                    confidence,
                    event_at,
                    source_message_id,
                    created_at
                FROM memories
                WHERE user_id = ?
                  AND status = 'active'
                  AND memory_type = ?
                ORDER BY importance DESC, updated_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, memory_type, limit)
            )

        else:

            cursor = conn.execute(
                """
                SELECT
                    id,
                    memory_type,
                    content,
                    importance,
                    confidence,
                    event_at,
                    source_message_id,
                    created_at
                FROM memories
                WHERE user_id = ?
                  AND status = 'active'
                ORDER BY importance DESC, updated_at DESC, id DESC
                LIMIT ?
                """,
                (user_id, limit)
            )

        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "memory_type": row[1],
            "content": row[2],
            "importance": row[3],
            "confidence": row[4],
            "event_at": row[5],
            "source_message_id": row[6],
            "created_at": row[7]
        }
        for row in rows
    ]


def search_memories(
    user_id: int,
    query: str,
    limit: int = 10
) -> List[Dict]:
    """
    Поиск воспоминаний по ключевым словам.

    Пока используется SQLite LIKE.
    Семантический поиск добавим отдельным этапом.
    """

    if not query or not query.strip():
        return []

    words = list(dict.fromkeys(
        re.findall(r"[^\W_]{2,}", query.lower(), flags=re.UNICODE)
    ))

    if not words:
        return []

    conditions = " AND ".join(
        ["LOWER(content) LIKE ?" for _ in words]
    )

    parameters = [user_id]
    parameters.extend([f"%{word}%" for word in words])
    parameters.append(limit)

    sql = f"""
        SELECT
            id,
            memory_type,
            content,
            importance,
            confidence,
            event_at,
            source_message_id,
            created_at
        FROM memories
        WHERE user_id = ?
          AND status = 'active'
          AND {conditions}
        ORDER BY importance DESC, updated_at DESC, id DESC
        LIMIT ?
    """

    with get_connection() as conn:

        cursor = conn.execute(sql, parameters)
        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "memory_type": row[1],
            "content": row[2],
            "importance": row[3],
            "confidence": row[4],
            "event_at": row[5],
            "source_message_id": row[6],
            "created_at": row[7]
        }
        for row in rows
    ]


def mark_memories_accessed(memory_ids: List[int]) -> None:
    """Отметка об использовании воспоминаний."""

    if not memory_ids:
        return

    placeholders = ",".join("?" for _ in memory_ids)

    with get_connection() as conn:

        conn.execute(
            f"""
            UPDATE memories
            SET
                access_count = access_count + 1,
                last_accessed_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
              AND status = 'active'
            """,
            memory_ids
        )


def update_memory(
    memory_id: int,
    user_id: int,
    content: Optional[str] = None,
    importance: Optional[int] = None,
    confidence: Optional[float] = None,
    event_at: Optional[str] = None
) -> bool:
    """Обновление существующего воспоминания."""

    if content is not None and not content.strip():
        raise ValueError("Содержание воспоминания не может быть пустым")

    if importance is not None and not 1 <= importance <= 5:
        raise ValueError("importance должен быть от 1 до 5")

    if confidence is not None and not 0 <= confidence <= 1:
        raise ValueError("confidence должен быть от 0 до 1")

    updates = []
    parameters = []

    if content is not None:
        updates.append("content = ?")
        parameters.append(content.strip())

    if importance is not None:
        updates.append("importance = ?")
        parameters.append(importance)

    if confidence is not None:
        updates.append("confidence = ?")
        parameters.append(confidence)

    if event_at is not None:
        updates.append("event_at = ?")
        parameters.append(event_at)

    if not updates:
        return False

    updates.append("updated_at = CURRENT_TIMESTAMP")

    parameters.extend([memory_id, user_id])

    with get_connection() as conn:

        cursor = conn.execute(
            f"""
            UPDATE memories
            SET {", ".join(updates)}
            WHERE id = ?
              AND user_id = ?
              AND status = 'active'
            """,
            parameters
        )

        return cursor.rowcount > 0


def deactivate_memory(
    memory_id: int,
    user_id: int
) -> bool:
    """Пометка воспоминания как неактуального."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            UPDATE memories
            SET
                status = 'inactive',
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
              AND user_id = ?
              AND status = 'active'
            """,
            (memory_id, user_id)
        )

        return cursor.rowcount > 0


# ============================================================
# СЖАТЫЕ ИТОГИ ДИАЛОГОВ
# ============================================================

def save_conversation_summary(
    user_id: int,
    summary: str,
    first_message_id: Optional[int] = None,
    last_message_id: Optional[int] = None
) -> int:
    """Сохранение итогового описания части диалога."""

    if not summary or not summary.strip():
        raise ValueError("Сводка не может быть пустой")

    with get_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO conversation_summaries (
                user_id,
                summary,
                first_message_id,
                last_message_id
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                summary.strip(),
                first_message_id,
                last_message_id
            )
        )

        return cursor.lastrowid


def get_latest_summaries(
    user_id: int,
    limit: int = 5
) -> List[Dict]:
    """Получение последних сводок диалогов."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            SELECT id, summary, first_message_id,
                   last_message_id, created_at
            FROM conversation_summaries
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit)
        )

        rows = cursor.fetchall()

    return [
        {
            "id": row[0],
            "summary": row[1],
            "first_message_id": row[2],
            "last_message_id": row[3],
            "created_at": row[4]
        }
        for row in rows
    ]


# ============================================================
# НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ
# ============================================================

def get_user_settings(user_id: int) -> Dict:

    with get_connection() as conn:

        cursor = conn.execute(
            """
            SELECT long_mode
            FROM user_settings
            WHERE user_id = ?
            """,
            (user_id,)
        )

        result = cursor.fetchone()

    return {
        "long_mode": bool(result[0]) if result else False
    }


def set_user_long_mode(
    user_id: int,
    long_mode: bool
) -> None:

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO user_settings (user_id, long_mode)
            VALUES (?, ?)
            ON CONFLICT(user_id)
            DO UPDATE SET long_mode = excluded.long_mode
            """,
            (user_id, int(long_mode))
        )


# ============================================================
# ПОЛНАЯ ОЧИСТКА ПАМЯТИ ПОЛЬЗОВАТЕЛЯ
# ============================================================

def clear_memory(user_id: int) -> None:
    """
    Полный сброс истории и долгосрочных воспоминаний.

    Настройки пользователя сохраняются.
    """

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM memories WHERE user_id = ?",
            (user_id,)
        )

        conn.execute(
            "DELETE FROM conversation_summaries WHERE user_id = ?",
            (user_id,)
        )

        conn.execute(
            "DELETE FROM messages WHERE user_id = ?",
            (user_id,)
        )

    logger.info(
        "Память пользователя %s полностью очищена",
        user_id
    )
