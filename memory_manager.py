
"""
Автоматическое управление долгосрочной памятью Алианы.

Ответственность модуля:
- получать новые, ещё не обработанные сообщения;
- извлекать устойчивые факты и значимые события через DeepSeek;
- сохранять воспоминания в SQLite;
- разделять реальные сведения о пользователе и события мира Астерион;
- подбирать только релевантные воспоминания и сводки.

Клиент API передаётся из ai_engine.py.
"""

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from memory import (
    get_connection,
    get_messages_since,
    get_memories,
    get_latest_summaries,
    save_memory,
    mark_memories_accessed,
)

logger = logging.getLogger(__name__)

# Сколько новых сообщений максимум анализировать за один запрос.
EXTRACTION_BATCH_SIZE = 40

# Ограничение количества воспоминаний, извлекаемых за один вызов.
MAX_MEMORIES_PER_BATCH = 8

# Сколько воспоминаний передавать в контекст одного ответа.
DEFAULT_RETRIEVAL_LIMIT = 8

# Сколько последних сводок проверять на релевантность.
SUMMARY_SEARCH_LIMIT = 20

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
    "оно", "быть", "был", "была", "были", "будет", "есть",
    "нет", "уже", "ещё", "еще", "только", "очень", "просто",
    "потом", "сейчас", "тогда", "здесь", "там", "этот", "эта",
    "эти", "того", "тому", "когда", "если", "потому", "чтобы",
    "может", "можно", "нужно", "хочу", "хотел", "хотела",
    "сказал", "сказала", "рассказал", "рассказала",
    "спросил", "спросила", "расскажи", "пожалуйста",
    "помнишь", "вспомни", "скажи", "назови",
}

# Упрощённые окончания русского языка.
# Нужны для сопоставления распространённых словоформ,
# а не для полноценного морфологического анализа.
RUSSIAN_SUFFIXES = sorted(
    {
        "иями", "ями", "ами", "иями", "ого", "ему",
        "ыми", "ими", "ее", "ие", "ые", "ое",
        "ей", "ий", "ый", "ой", "ая", "яя",
        "ою", "ею", "ую", "юю", "ам", "ям",
        "ах", "ях", "ов", "ев", "ей", "ом",
        "ем", "ым", "им", "а", "я", "ы", "и",
        "у", "ю", "е", "о", "ь",
    },
    key=len,
    reverse=True,
)

# Защита от одновременной обработки новых сообщений одного пользователя.
_user_locks: Dict[int, asyncio.Lock] = {}


def init_memory_manager() -> None:
    """
    Создаёт служебную таблицу менеджера памяти.

    Таблица хранит ID последнего обработанного сообщения для каждого
    пользователя.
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
        row = conn.execute(
            """
            SELECT last_processed_message_id
            FROM memory_processing_state
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()

    return int(row[0]) if row else 0


def _set_last_processed_id(user_id: int, message_id: int) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO memory_processing_state (
                user_id,
                last_processed_message_id,
                updated_at
            )
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id)
            DO UPDATE SET
                last_processed_message_id =
                    excluded.last_processed_message_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, message_id),
        )


def _get_user_lock(user_id: int) -> asyncio.Lock:
    lock = _user_locks.get(user_id)

    if lock is None:
        lock = asyncio.Lock()
        _user_locks[user_id] = lock

    return lock


def _build_extraction_prompt(messages: List[Dict[str, Any]]) -> str:
    """Формирует запрос на извлечение воспоминаний."""

    conversation = []

    for item in messages:
        role = "ПОЛЬЗОВАТЕЛЬ" if item["role"] == "user" else "АЛИАНА"

        conversation.append(
            f'ID сообщения: {item["id"]}\n'
            f'Автор: {role}\n'
            f'Текст: {item["content"]}'
        )

    conversation_text = "\n\n".join(conversation)

    return f"""
Проанализируй фрагмент переписки и извлеки информацию,
которую действительно стоит сохранить в долгосрочной памяти.

ПРАВИЛА ИЗВЛЕЧЕНИЯ:

1. Сохраняй только значимые, явно сообщённые или подтверждённые факты.
2. Не выдумывай сведения и не делай далеко идущих предположений.
3. Не сохраняй приветствия, обычные вопросы, случайные реплики
   и временные детали, не имеющие будущей ценности.
4. Не записывай слова Алианы как факты о пользователе,
   если пользователь их явно не подтвердил.
5. Не создавай несколько воспоминаний с одинаковым смыслом.
6. Формулируй каждое воспоминание самостоятельно и понятно,
   чтобы оно было понятно даже без исходной переписки.
7. Сохраняй важные даты, имена, места, обещания и причинно-следственные связи.
8. Не сохраняй пароли, токены, ключи API и другие секреты.
9. Если подходящей информации нет, верни пустой массив memories.

ОСОБЕННО ВАЖНО — РАЗДЕЛЯЙ КОНТЕКСТ:

У каждого воспоминания должно быть поле scope:

- USER: реальные сведения о пользователе, его жизни, работе,
  интересах, предпочтениях, планах и отношениях вне вымышленного сюжета.
- STORY: события совместной интерактивной истории, путешествия,
  встречи, действия и обстоятельства мира Астерион.
- ALIANA: устойчивые сведения о самой Алиане, её опыте,
  отношениях с другими персонажами, обещаниях и изменениях её состояния.

Не превращай ролевые события в реальные факты о пользователе.
Если контекст неоднозначен, не сохраняй такое воспоминание.

ТИПЫ ПАМЯТИ:

fact         — устойчивый факт;
event        — значимое событие;
preference   — предпочтение;
promise      — обещание;
relationship — отношения;
goal         — цель;
other        — прочая важная информация.

ВАЖНОСТЬ:
1 — низкая, 2 — небольшая, 3 — средняя,
4 — высокая, 5 — критически важная для дальнейшего общения.

УВЕРЕННОСТЬ:
Число от 0 до 1. Не ставь 1, если формулировка неоднозначна.

ИСТОЧНИК:
source_message_id должен указывать на ID сообщения ПОЛЬЗОВАТЕЛЯ,
из которого непосредственно следует факт.
Если факт подтверждён несколькими сообщениями, укажи наиболее
подходящее сообщение пользователя.
Не используй ID сообщения Алианы.

Верни СТРОГО JSON без Markdown и пояснений:

{{
  "memories": [
    {{
      "scope": "USER",
      "memory_type": "fact",
      "content": "Понятная самостоятельная формулировка воспоминания",
      "importance": 3,
      "confidence": 0.95,
      "event_at": null,
      "source_message_id": 123
    }}
  ]
}}

Не более {MAX_MEMORIES_PER_BATCH} воспоминаний.

ПЕРЕПИСКА:

{conversation_text}
""".strip()


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Разбирает JSON, в том числе если модель добавила Markdown-обёртку."""

    text = (raw_text or "").strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("Модель не вернула корректный JSON")

    return json.loads(text[start:end + 1])


def _normalize_content(content: str) -> str:
    """Нормализация текста для проверки точных дубликатов."""

    return " ".join(content.casefold().split()).strip()


def _prepare_memory(
    item: Dict[str, Any],
    user_message_ids: Set[int],
) -> Optional[Dict[str, Any]]:
    """Проверяет и нормализует одно воспоминание."""

    if not isinstance(item, dict):
        return None

    scope = str(item.get("scope", "")).upper().strip()

    if scope not in ALLOWED_SCOPES:
        return None

    memory_type = str(
        item.get("memory_type", "other")
    ).strip()

    if memory_type not in ALLOWED_MEMORY_TYPES:
        memory_type = "other"

    content = str(item.get("content", "")).strip()

    if not content:
        return None

    source_id = item.get("source_message_id")

    try:
        source_id = int(source_id)
    except (TypeError, ValueError):
        return None

    if source_id not in user_message_ids:
        return None

    try:
        importance = int(item.get("importance", 3))
    except (TypeError, ValueError):
        importance = 3

    importance = max(1, min(5, importance))

    try:
        confidence = float(item.get("confidence", 0.7))
    except (TypeError, ValueError):
        confidence = 0.7

    confidence = max(0.0, min(1.0, confidence))

    event_at = item.get("event_at")

    if event_at is not None:
        event_at = str(event_at).strip() or None

    # Scope пока хранится внутри content.
    # Отдельный столбец БД будет рассматриваться на следующем этапе.
    scoped_content = f"[{scope}] {content}"

    return {
        "memory_type": memory_type,
        "content": scoped_content,
        "importance": importance,
        "confidence": confidence,
        "event_at": event_at,
        "source_message_id": source_id,
    }


async def extract_memories(
    messages: List[Dict[str, Any]],
    client: Any,
    model: str,
) -> List[Dict[str, Any]]:
    """Извлекает воспоминания из переданного фрагмента переписки."""

    if not messages:
        return []

    user_message_ids = {
        int(item["id"])
        for item in messages
        if item.get("role") == "user"
    }

    if not user_message_ids:
        return []

    prompt = _build_extraction_prompt(messages)

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты — модуль извлечения долгосрочной памяти. "
                    "Твоя задача — точно извлекать подтверждённые факты. "
                    "Возвращай только JSON."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.1,
        max_tokens=1400,
    )

    raw_text = response.choices[0].message.content or ""
    data = _parse_json_response(raw_text)

    raw_memories = data.get("memories", [])

    if not isinstance(raw_memories, list):
        raise ValueError("Поле memories должно быть массивом")

    prepared = []

    for item in raw_memories[:MAX_MEMORIES_PER_BATCH]:
        memory = _prepare_memory(item, user_message_ids)

        if memory:
            prepared.append(memory)

    return prepared


async def process_new_messages(
    user_id: int,
    client: Any,
    model: str,
) -> int:
    """Обрабатывает новые сообщения и сохраняет воспоминания."""

    lock = _get_user_lock(user_id)

    async with lock:
        last_processed_id = _get_last_processed_id(user_id)

        messages = get_messages_since(
            user_id,
            after_id=last_processed_id,
            limit=EXTRACTION_BATCH_SIZE,
        )

        if not messages:
            return 0

        user_messages = [
            item for item in messages
            if item["role"] == "user"
        ]

        if not user_messages:
            _set_last_processed_id(user_id, messages[-1]["id"])
            return 0

        extracted = await extract_memories(
            messages=messages,
            client=client,
            model=model,
        )

        existing = get_memories(user_id, limit=1000)

        existing_contents = {
            _normalize_content(item["content"])
            for item in existing
        }

        created = 0

        for item in extracted:
            normalized = _normalize_content(item["content"])

            if normalized in existing_contents:
                continue

            save_memory(
                user_id=user_id,
                content=item["content"],
                memory_type=item["memory_type"],
                importance=item["importance"],
                confidence=item["confidence"],
                event_at=item["event_at"],
                source_message_id=item["source_message_id"],
            )

            existing_contents.add(normalized)
            created += 1

        # Указатель обновляется только после успешной обработки.
        _set_last_processed_id(user_id, messages[-1]["id"])

        logger.info(
            "Обработка памяти пользователя %s завершена: "
            "новых воспоминаний — %s, сообщений — %s",
            user_id,
            created,
            len(messages),
        )

        return created


def _stem_russian_word(word: str) -> str:
    """
    Упрощённо приводит русское слово к основе.

    Примеры:
    конь -> кон
    коня -> кон
    лошадь -> лошад
    лошади -> лошад

    Это не полноценный морфологический анализатор.
    """

    word = word.casefold().strip()

    if len(word) < 4:
        return word

    for suffix in RUSSIAN_SUFFIXES:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]

            if len(stem) >= 3:
                return stem

    return word


def _extract_search_terms(query: str) -> List[str]:
    """Выделяет полезные слова и основы для поиска."""

    words = re.findall(
        r"[^\W_]{3,}",
        query.casefold(),
        flags=re.UNICODE,
    )

    result = []

    for word in words:
        if word in STOP_WORDS:
            continue

        stem = _stem_russian_word(word)

        if stem and stem not in result:
            result.append(stem)

    return result[:8]


def _tokenize_content(content: str) -> Set[str]:
    """Выделяет слова из воспоминания или сводки."""

    # Убираем служебные обозначения областей памяти.
    content = re.sub(
        r"\[(USER|STORY|ALIANA)\]",
        "",
        content,
        flags=re.IGNORECASE,
    )

    words = re.findall(
        r"[^\W_]{3,}",
        content.casefold(),
        flags=re.UNICODE,
    )

    return {
        _stem_russian_word(word)
        for word in words
        if word
    }


def _score_text(
    query_terms: List[str],
    content: str,
) -> int:
    """
    Оценивает совпадение запроса с текстом.

    Возвращает количество совпавших смысловых основ.
    Нулевой результат означает отсутствие найденной связи.
    """

    if not query_terms:
        return 0

    content_terms = _tokenize_content(content)

    return sum(
        1
        for term in query_terms
        if term in content_terms
    )


def retrieve_memories(
    user_id: int,
    query: str,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
) -> List[Dict[str, Any]]:
    """
    Подбирает воспоминания по текущему сообщению.

    Важно:
    если релевантных воспоминаний нет, возвращается пустой список.

    Система больше не подставляет случайные воспоминания только
    из-за высокой важности или уверенности.
    """

    terms = _extract_search_terms(query)

    if not terms:
        return []

    all_memories = get_memories(user_id, limit=1000)

    scored: List[Tuple[int, Dict[str, Any]]] = []

    for item in all_memories:
        score = _score_text(
            terms,
            item["content"],
        )

        if score > 0:
            scored.append((score, item))

    scored.sort(
        key=lambda pair: (
            pair[0],
            pair[1]["importance"],
            pair[1]["confidence"],
        ),
        reverse=True,
    )

    memories = [
        item
        for _, item in scored[:limit]
    ]

    if memories:
        mark_memories_accessed(
            [item["id"] for item in memories]
        )

    return memories


def retrieve_relevant_summaries(
    user_id: int,
    query: str,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """
    Находит только те сводки, которые связаны с текущим сообщением.

    Последние сводки больше не добавляются автоматически.
    """

    terms = _extract_search_terms(query)

    if not terms:
        return []

    summaries = get_latest_summaries(
        user_id,
        limit=SUMMARY_SEARCH_LIMIT,
    )

    scored: List[Tuple[int, Dict[str, Any]]] = []

    for item in summaries:
        summary_text = item.get("summary", "")

        score = _score_text(
            terms,
            summary_text,
        )

        if score > 0:
            scored.append((score, item))

    scored.sort(
        key=lambda pair: (
            pair[0],
            pair[1].get("updated_at", ""),
            pair[1].get("id", 0),
        ),
        reverse=True,
    )

    selected = [
        item
        for _, item in scored[:limit]
    ]

    # Возвращаем выбранные сводки в хронологическом порядке,
    # если у них есть идентификаторы.
    selected.sort(
        key=lambda item: (
            item.get("created_at", ""),
            item.get("id", 0),
        )
    )

    return selected


def build_memory_context(
    user_id: int,
    query: str,
    memory_limit: int = DEFAULT_RETRIEVAL_LIMIT,
    summary_limit: int = 3,
) -> str:
    """Формирует блок релевантной долговременной памяти."""

    memories = retrieve_memories(
        user_id=user_id,
        query=query,
        limit=memory_limit,
    )

    summaries = retrieve_relevant_summaries(
        user_id=user_id,
        query=query,
        limit=summary_limit,
    )

    if not memories and not summaries:
        return ""

    sections = [
        "ДОЛГОСРОЧНАЯ ПАМЯТЬ АЛИАНЫ",
        (
            "Ниже приведены сведения, найденные по теме текущего "
            "сообщения. Используй их только в подходящем контексте."
        ),
        (
            "USER — реальные сведения о пользователе. "
            "STORY — события вымышленной истории. "
            "ALIANA — личный опыт и сведения об Алиане."
        ),
        (
            "Не смешивай эти области памяти. "
            "Не упоминай воспоминание только ради демонстрации того, "
            "что ты его помнишь."
        ),
        "Если воспоминание не относится к текущей ситуации, "
        "не используй его в ответе.",
    ]

    if memories:
        sections.append("\nРЕЛЕВАНТНЫЕ ВОСПОМИНАНИЯ:")

        for item in memories:
            sections.append(
                f'- [{item["memory_type"]}; '
                f'важность {item["importance"]}/5; '
                f'уверенность {item["confidence"]:.2f}] '
                f'{item["content"]}'
            )

    if summaries:
        sections.append("\nРЕЛЕВАНТНЫЕ СВОДКИ:")

        for item in summaries:
            sections.append(
                f'- {item["summary"]}'
            )

    return "\n".join(sections)
