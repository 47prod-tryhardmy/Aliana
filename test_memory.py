from memory import (
    init_db,
    save_message,
    save_memory,
    get_memories,
    search_memories,
    clear_memory
)

TEST_USER = 999999999

# Создание таблиц
init_db()

# Сохранение сообщения
message_id = save_message(
    TEST_USER,
    "user",
    "Я вырос в северном поселении"
)

# Сохранение воспоминания
memory_id = save_memory(
    user_id=TEST_USER,
    content="Пользователь вырос в северном поселении",
    memory_type="fact",
    importance=4,
    confidence=1.0,
    source_message_id=message_id
)

# Получение воспоминаний
print("Все воспоминания:")
print(get_memories(TEST_USER))

# Поиск
print("Результат поиска:")
print(search_memories(TEST_USER, "северном поселении"))

# Удаление тестовых данных
clear_memory(TEST_USER)

print("Тест завершён!")
