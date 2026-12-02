    return result[:8]


def retrieve_memories(
    user_id: int,
    query: str,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
) -> List[Dict[str, Any]]:
    """
    Подбирает воспоминания по текущему сообщению.

    Поиск выполняется в Python через casefold(), чтобы корректно
    обрабатывать русский текст: встроенная SQLite LOWER() не выполняет
    полноценное преобразование регистра для кириллицы.
    """

    terms = _extract_search_terms(query)
    all_memories = get_memories(user_id, limit=1000)

    if terms:
        scored = []
        for item in all_memories:
            content = item["content"].casefold()
            matched = sum(1 for term in terms if term in content)
            if matched:
                scored.append((matched, item))

        scored.sort(
            key=lambda pair: (
                pair[0],
                pair[1]["importance"],
                pair[1]["confidence"],
            ),
            reverse=True,
        )
        memories = [item for _, item in scored[:limit]]
    else:
        memories = sorted(
            all_memories,
            key=lambda item: (item["importance"], item["confidence"]),
            reverse=True,
        )[:limit]

    # Если совпадений нет, используем наиболее важные воспоминания
    # как резервный контекст, чтобы не терять ключевые сведения.
    if not memories:
        memories = sorted(
            all_memories,
            key=lambda item: (item["importance"], item["confidence"]),
            reverse=True,
        )[:min(5, limit)]

    if memories:
        mark_memories_accessed([item["id"] for item in memories])

    return memories


def build_memory_context(
    user_id: int,
    query: str,
    memory_limit: int = DEFAULT_RETRIEVAL_LIMIT,
    summary_limit: int = 3,
) -> str:
    """
    Формирует текстовый блок памяти для системного контекста AI.

    Возвращает пустую строку, если подходящей информации нет.
    """

    memories = retrieve_memories(
        user_id=user_id,
        query=query,
        limit=memory_limit,
    )

    summaries = get_latest_summaries(
        user_id,
        limit=summary_limit,
    )

    if not memories and not summaries:
        return ""

    sections = [
        "ДОЛГОСРОЧНАЯ ПАМЯТЬ АЛИАНЫ",
        "Используй эти сведения только если они относятся к текущему разговору.",
        "Не выдумывай воспоминания и не смешивай реальные факты с сюжетом.",
    ]

    if memories:
        sections.append("\nВАЖНЫЕ ВОСПОМИНАНИЯ:")

        for item in memories:
            sections.append(
                f'- [{item["memory_type"]}; '
                f'важность {item["importance"]}/5; '
                f'уверенность {item["confidence"]:.2f}] '
                f'{item["content"]}'
            )

    if summaries:
        sections.append("\nСВОДКИ ПРЕДЫДУЩИХ ДИАЛОГОВ:")

        for item in reversed(summaries):
            sections.append(f'- {item["summary"]}')

    return "\n".join(sections)
