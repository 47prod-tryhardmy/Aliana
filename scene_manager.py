
# scene_manager.py

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from memory import get_connection

logger = logging.getLogger(__name__)

MAX_RECENT_EVENTS = 8
MAX_HISTORY_MESSAGES = 14

_user_locks: Dict[int, asyncio.Lock] = {}
_initialized = False


def init_scene_manager() -> None:
    """Создаёт таблицу оперативного состояния сцены."""
    global _initialized

    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scene_state (
                user_id INTEGER PRIMARY KEY,
                location TEXT NOT NULL DEFAULT '',
                participants TEXT NOT NULL DEFAULT '[]',
                activity TEXT NOT NULL DEFAULT '',
                relationship_state TEXT NOT NULL DEFAULT '',
                recent_events TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    _initialized = True


def _ensure_initialized() -> None:
    if not _initialized:
        init_scene_manager()


def _clean_text(value: Any, limit: int = 1000) -> Optional[str]:
    if value is None:
        return None

    text = re.sub(r"\s+", " ", str(value)).strip()

    if not text:
        return None

    return text[:limit]


def _decode_list(value: Any) -> List[str]:
    try:
        result = json.loads(value or "[]")
    except (TypeError, ValueError, json.JSONDecodeError):
        return []

    if not isinstance(result, list):
        return []

    cleaned = []

    for item in result:
        item = _clean_text(item, 300)

        if item and item not in cleaned:
            cleaned.append(item)

    return cleaned


def _ensure_user_scene(user_id: int) -> None:
    _ensure_initialized()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO scene_state (user_id)
            VALUES (?)
            """,
            (user_id,)
        )


def get_scene(user_id: int) -> Dict[str, Any]:
    """Получает последнее сохранённое состояние сцены."""

    _ensure_user_scene(user_id)

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                user_id,
                location,
                participants,
                activity,
                relationship_state,
                recent_events,
                updated_at
            FROM scene_state
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

    if row is None:
        return {
            "user_id": user_id,
            "location": "",
            "participants": [],
            "activity": "",
            "relationship_state": "",
            "recent_events": [],
            "updated_at": None
        }

    return {
        "user_id": row[0],
        "location": row[1],
        "participants": _decode_list(row[2]),
        "activity": row[3],
        "relationship_state": row[4],
        "recent_events": _decode_list(row[5]),
        "updated_at": row[6]
    }


def _parse_json(raw: str) -> Dict[str, Any]:
    """Извлекает JSON из ответа модели."""

    raw = (raw or "").strip()

    raw = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw,
        flags=re.IGNORECASE
    )

    raw = re.sub(r"\s*```$", "", raw)

    try:
        result = json.loads(raw)

    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")

        if start == -1 or end <= start:
            raise ValueError("Модель не вернула JSON состояния сцены")

        result = json.loads(raw[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Ответ модели должен быть JSON-объектом")

    return result


def _prepare_history(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Ограничивает размер истории, передаваемой анализатору сцены."""

    result = []

    for message in history[-MAX_HISTORY_MESSAGES:]:
        role = str(message.get("role", "unknown"))
        content = _clean_text(message.get("content", ""), 1600)

        if content:
            result.append({
                "role": role,
                "content": content
            })

    return result


def _build_update_prompt(
    current: Dict[str, Any],
    history: List[Dict[str, Any]],
    user_message: str
) -> str:
    """Формирует задание для модели, анализирующей изменения сцены."""

    current_state = {
        "location": current.get("location") or None,
        "participants": current.get("participants") or None,
        "activity": current.get("activity") or None,
        "relationship_state": current.get("relationship_state") or None,
        "recent_events": current.get("recent_events") or []
    }

    history_data = _prepare_history(history)

    return f"""
Ты — специальный модуль отслеживания непрерывности сцены
интерактивной новеллы.

Твоя задача — определить, что изменилось в текущей сцене,
и вернуть только подтверждённые изменения.

ТЕКУЩЕЕ СОХРАНЁННОЕ СОСТОЯНИЕ:

{json.dumps(current_state, ensure_ascii=False)}

ПОСЛЕДНИЕ СООБЩЕНИЯ:

{json.dumps(history_data, ensure_ascii=False)}

НОВОЕ СООБЩЕНИЕ ПОЛЬЗОВАТЕЛЯ:

{json.dumps(user_message, ensure_ascii=False)}

ПОЛЯ СОСТОЯНИЯ:

location:
Текущее физическое местоположение персонажей.

participants:
Полный список персонажей, которые сейчас участвуют в сцене.

activity:
Чем персонажи непосредственно заняты в данный момент.

relationship_state:
Актуальное состояние взаимодействия между персонажами.
Указывай только то, что подтверждается перепиской.

recent_events:
Новые значимые события, произошедшие в сцене.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:

1. Не выдумывай места, действия, перемещения, события и эмоции.

2. Прямое исправление пользователя имеет наивысший приоритет.
Например:
«Нет, мы у меня дома, ты забыла».
В таком случае location необходимо изменить на «дом пользователя».

3. Не возвращай Алиану в пекарню только потому,
что она работает там согласно своей биографии.

4. Если поле не изменилось, возвращай null.

5. Не стирай известное местоположение, если оно просто
не упоминается в новом сообщении.

6. Если персонажи явно переместились в другое место,
обнови location.

7. Не путай планы с уже произошедшими событиями.

8. Не приписывай пользователю действий, которых он не описывал.

9. Если изменился состав участников, верни полный актуальный список.

10. Не дублируй события, которые уже находятся в recent_events.

11. Если изменений нет, верни null во всех полях,
а recent_events оставь пустым списком.

12. Отвечай на русском языке.

Верни СТРОГО JSON без Markdown и пояснений:

{{
    "location": null,
    "participants": null,
    "activity": null,
    "relationship_state": null,
    "recent_events": []
}}

Для неизменившихся полей используй null.
""".strip()


def _apply_patch(user_id: int, patch: Dict[str, Any]) -> None:
    """Сохраняет только новые подтверждённые изменения."""

    current = get_scene(user_id)

    location = _clean_text(patch.get("location"))
    activity = _clean_text(patch.get("activity"))
    relationship_state = _clean_text(
        patch.get("relationship_state")
    )

    participants = None

    if isinstance(patch.get("participants"), list):
        participants = []

        for value in patch["participants"][:20]:
            item = _clean_text(value, 120)

            if item and item not in participants:
                participants.append(item)

    new_events = []

    if isinstance(patch.get("recent_events"), list):
        for value in patch["recent_events"][:3]:
            item = _clean_text(value, 300)

            if item and item not in new_events:
                new_events.append(item)

    old_events = current.get("recent_events", [])
    merged_events = list(old_events)

    for event in new_events:
        if event not in merged_events:
            merged_events.append(event)

    merged_events = merged_events[-MAX_RECENT_EVENTS:]

    with get_connection() as conn:
        conn.execute(
            """
            UPDATE scene_state
            SET
                location = ?,
                participants = ?,
                activity = ?,
                relationship_state = ?,
                recent_events = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?
            """,
            (
                location if location is not None
                else current.get("location", ""),

                json.dumps(
                    participants if participants is not None
                    else current.get("participants", []),
                    ensure_ascii=False
                ),

                activity if activity is not None
                else current.get("activity", ""),

                relationship_state if relationship_state is not None
                else current.get("relationship_state", ""),

                json.dumps(merged_events, ensure_ascii=False),

                user_id
            )
        )


async def update_scene(
    user_id: int,
    history: List[Dict[str, Any]],
    user_message: str,
    client: Any,
    model: str
) -> Dict[str, Any]:
    """
    Анализирует новое сообщение и обновляет состояние сцены.

    Выполняется до генерации ответа Алианы.
    При ошибке анализа прежнее состояние сохраняется.
    """

    if user_id not in _user_locks:
        _user_locks[user_id] = asyncio.Lock()

    async with _user_locks[user_id]:
        current = get_scene(user_id)

        try:
            prompt = _build_update_prompt(
                current=current,
                history=history,
                user_message=user_message
            )

            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Ты анализируешь состояние текущей сцены. "
                            "Не додумывай факты. Отвечай строго JSON."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=650
            )

            raw = response.choices[0].message.content or "{}"

            patch = _parse_json(raw)

            _apply_patch(user_id, patch)

        except Exception:
            logger.exception(
                "Ошибка обновления сцены пользователя %s",
                user_id
            )

        return get_scene(user_id)


def build_scene_context(user_id: int) -> str:
    """Формирует блок актуальной сцены для системного промпта."""

    scene = get_scene(user_id)

    location = scene.get("location") or "не установлено"
    participants = scene.get("participants") or []
    activity = scene.get("activity") or "не уточнена"
    relationship = scene.get("relationship_state") or "не уточнено"
    events = scene.get("recent_events") or []

    lines = [
        "ТЕКУЩЕЕ СОСТОЯНИЕ СЦЕНЫ",
        f"Местоположение: {location}",
        "Участники: " + (
            ", ".join(participants)
            if participants else "не уточнены"
        ),
        f"Текущая деятельность: {activity}",
        f"Состояние взаимодействия: {relationship}"
    ]

    if events:
        lines.append("Недавние события:")

        for event in events:
            lines.append(f"- {event}")

    lines.extend([
        "",
        "ПРАВИЛА НЕПРЕРЫВНОСТИ СЦЕНЫ:",
        "- Считай указанное местоположение актуальным, "
        "пока не подтверждено перемещение.",
        "- Не подменяй текущую сцену исходной локацией "
        "из биографии Алианы.",
        "- Не выдумывай перемещения и действия.",
        "- Исправления пользователя принимай как приоритетное уточнение.",
        "- Если местоположение не установлено, не называй конкретное "
        "место как факт."
    ])

    return "\n".join(lines)


def clear_scene(user_id: int) -> None:
    """Удаляет оперативное состояние сцены при сбросе диалога."""

    _ensure_initialized()

    with get_connection() as conn:
        conn.execute(
            "DELETE FROM scene_state WHERE user_id = ?",
            (user_id,)
        )
