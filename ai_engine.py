
# ai_engine.py

import os
import re
import logging
import asyncio
from typing import List, Dict

from dotenv import load_dotenv
from openai import AsyncOpenAI

from memory_manager import (
    build_memory_context,
    process_new_messages
)

from scene_manager import (
    init_scene_manager,
    update_scene,
    build_scene_context
)

from memory import (
    save_message,
    get_context,
    get_user_settings
)

load_dotenv()

logger = logging.getLogger(__name__)

client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    max_retries=3
)

MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

SHORT_TOKENS = 220
LONG_TOKENS = 650

MAX_CONTINUATIONS = 3

_memory_tasks = set()


def initialize_ai_engine():
    """Инициализация оперативной памяти сцены."""
    init_scene_manager()


async def _process_memory_background(user_id: int):
    """Фоновое извлечение долговременных воспоминаний."""

    try:
        created = await process_new_messages(
            user_id=user_id,
            client=client,
            model=MODEL
        )

        if created:
            logger.info(
                "Создано новых воспоминаний: %s",
                created
            )

    except Exception:
        logger.exception(
            "Ошибка фоновой обработки памяти пользователя %s",
            user_id
        )


def schedule_memory_processing(user_id: int):
    """Запускает фоновую обработку долговременной памяти."""

    task = asyncio.create_task(
        _process_memory_background(user_id)
    )

    _memory_tasks.add(task)
    task.add_done_callback(_memory_tasks.discard)


def load_character() -> str:
    """Загружает описание персонажа."""

    with open("character.txt", "r", encoding="utf-8") as file:
        return file.read().strip()


CHARACTER = load_character()


def build_system_prompt(long_mode: bool) -> str:
    """Создаёт системный промпт Алианы."""

    if long_mode:
        format_instruction = """
ФОРМАТ ОТВЕТА (ДЛИННЫЙ РЕЖИМ):

Чередуй художественное повествование и диалоги.

1. Действия, эмоции, мысли и ощущения Алианы описывай от первого
лица курсивом, отдельными абзацами.
2. Реплики оформляй отдельными строками через тире, без кавычек.
3. Используй несколько чередующихся абзацев, если этого требует сцена.
4. Допускаются подробные описания жестов, мимики и обстановки.
5. Сохраняй естественный художественный стиль.

Не превращай ответ в сплошной рассказ.
Не злоупотребляй описаниями.
"""

    else:
        format_instruction = """
ФОРМАТ ОТВЕТА (КОРОТКИЙ РЕЖИМ):

1. Начинай с одного короткого описания действия или эмоции
от первого лица курсивом.
2. Затем пиши одну законченную реплику через тире, без кавычек.
3. Используй естественную разговорную речь.
4. Не добавляй длинных описаний и лишних абзацев.
"""

    return f"""{CHARACTER}

{format_instruction}

ОБЩИЕ ПРАВИЛА:

- Всегда оставайся Алианой.
- Соблюдай факты и хронологию диалога.
- Не управляй персонажем пользователя.
- Не повторяй уже сказанное без необходимости.
- Не раскрывай внутренние рассуждения.
- Завершай ответ логически законченным предложением.
- Не обрывай реплики и описания посреди мысли.

ПРАВИЛА СОХРАНЕНИЯ КОНТЕКСТА:

- Текущее состояние сцены важнее исходной обстановки из биографии.
- Если ты работаешь в пекарне, это не означает, что текущая сцена
  происходит в пекарне.
- Не забывай о перемещениях персонажей.
- Не возвращай персонажей в прежнее место без сюжетной причины.
- Если пользователь исправляет тебя, принимай исправление.
- Не выдумывай события, которые не происходили.
"""


async def request_completion(
    messages: List[Dict],
    max_tokens: int
):
    """Отправляет запрос к DeepSeek."""

    return await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=max_tokens
    )


def trim_incomplete_answer(text: str) -> str:
    """Удаляет незавершённый последний фрагмент."""

    text = (text or "").strip()

    if not text:
        return text

    if re.search(r'[.!?…][»"”’)]*$', text):
        return text

    matches = list(
        re.finditer(r'[.!?…][»"”’)]*', text)
    )

    if matches:
        return text[:matches[-1].end()].strip()

    return text


async def generate_answer(
    user_id: int,
    user_message: str
) -> str:
    """Генерирует ответ с учётом сцены и долговременной памяти."""

    # 1. Сохраняем новое сообщение пользователя.
    save_message(
        user_id,
        "user",
        user_message
    )

    # 2. Получаем настройки пользователя.
    settings = get_user_settings(user_id)

    long_mode = settings.get(
        "long_mode",
        False
    )

    # 3. Получаем историю переписки.
    history = get_context(
        user_id,
        max_messages=16 if long_mode else 10
    )

    # 4. Обновляем оперативное состояние сцены.
    # Выполняется до генерации ответа Алианы.
    await update_scene(
        user_id=user_id,
        history=history,
        user_message=user_message,
        client=client,
        model=MODEL
    )

    # 5. Формируем основной системный промпт.
    system_prompt = build_system_prompt(long_mode)

    # 6. Добавляем текущее состояние сцены.
    scene_context = build_scene_context(user_id)

    if scene_context:
        system_prompt += (
            "\n\n"
            + scene_context
        )

    # 7. Добавляем релевантные долговременные воспоминания.
    memory_context = build_memory_context(
        user_id=user_id,
        query=user_message
    )

    if memory_context:
        system_prompt += (
            "\n\n"
            + memory_context
        )

    # 8. Собираем сообщения для основной модели.
    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        *history
    ]

    max_tokens = (
        LONG_TOKENS
        if long_mode
        else SHORT_TOKENS
    )

    try:
        # 9. Первая генерация ответа.
        response = await request_completion(
            messages,
            max_tokens
        )

        answer = (
            response.choices[0].message.content
            or ""
        )

        finish_reason = response.choices[0].finish_reason

        # 10. Продолжение, если модель оборвала ответ.
        continuation_count = 0

        while (
            finish_reason == "length"
            and continuation_count < MAX_CONTINUATIONS
        ):
            continuation_count += 1

            continuation_messages = messages + [
                {
                    "role": "assistant",
                    "content": answer
                },
                {
                    "role": "user",
                    "content": (
                        "Продолжи ответ строго с места остановки. "
                        "Не повторяй предыдущий текст. "
                        "Закончи текущую мысль и заверши ответ "
                        "логически законченным предложением. "
                        "Сохраняй установленный формат общения."
                    )
                }
            ]

            response = await request_completion(
                continuation_messages,
                350 if long_mode else 180
            )

            continuation = (
                response.choices[0].message.content
                or ""
            )

            finish_reason = response.choices[0].finish_reason

            answer += continuation

        # 11. Удаляем незаконченный фрагмент.
        if finish_reason == "length":
            answer = trim_incomplete_answer(answer)

        answer = answer.strip()

        if not answer:
            answer = "*Алиана ненадолго задумалась.*"

    except Exception:
        logger.exception("Ошибка генерации ответа")

        answer = (
            "*Алиана задумалась, подбирая слова...*"
        )

    # 12. Сохраняем ответ Алианы.
    save_message(
        user_id,
        "assistant",
        answer
    )

    # 13. Запускаем обработку долговременной памяти.
    schedule_memory_processing(user_id)

    return answer
