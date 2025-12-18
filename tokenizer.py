import datasets
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from tqdm import tqdm
# === НАСТРОЙКИ ===
VOCAB_SIZE = 16384
BATCH_SIZE = 1000
SPECIAL_TOKENS = ["<|endoftext|>", "<|padding|>"]

# Наш список неприкосновенных слов
# === ОБНОВЛЕННЫЙ СПИСОК (Добавим lowercase версии для надежности) ===
BASE_SQL_KEYWORDS = [
    "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE", "JOIN",
    "INNER", "LEFT", "RIGHT", "OUTER", "GROUP", "BY", "ORDER",
    "HAVING", "LIMIT", "OFFSET", "DISTINCT", "VALUES", "SET", "INTO",
    "AS", "AND", "OR", "NOT", "NULL", "TRUE", "FALSE", "LIKE",
    "BETWEEN", "EXISTS", "IN", "IS", "CASE", "WHEN", "THEN", "ELSE",
    "END", "COUNT", "SUM", "AVG", "MAX", "MIN", "ROUND", "ABS",
    "CAST", "COALESCE", "CREATE", "TABLE", "DROP", "ALTER", "ADD",
    "COLUMN", "PRIMARY", "FOREIGN", "KEY", "REFERENCES", "DEFAULT",
    "CONSTRAINT", "INT", "INTEGER", "BIGINT", "VARCHAR", "TEXT",
    "BOOLEAN", "DATE", "DATETIME", "TIMESTAMP", "FLOAT", "DECIMAL",
    "NUMERIC", "JSON", "question", "context", "answer", "schema",
    "database", "id", "asc", "desc"
]

# Создаем список, где есть и "SELECT", и "select"
SQL_KEYWORDS = []
for word in BASE_SQL_KEYWORDS:
    SQL_KEYWORDS.append(word)  # UPPER
    SQL_KEYWORDS.append(word.lower())  # lower


def get_training_corpus():
    # --- ЭТАП 0: АГРЕССИВНЫЙ БУСТИНГ ---
    print("Boosting SQL keywords priority (x5000)...")

    # Хитрость: мы подаем каждое слово отдельно, окруженное пробелами или границами.
    # Это заставит BPE считать их идеальными цельными токенами.

    # Пакет только из ключевых слов
    keywords_batch = SQL_KEYWORDS * 100  # Список длиной ~14000

    # Повторяем этот пакет много раз
    for _ in range(50):  # Итого 50 * 100 = 5000 раз каждое слово
        yield keywords_batch

    # --- ЭТАП 1: SQL ДАТАСЕТ ---
    print("Loading SQL dataset...")
    sql_dataset = datasets.load_dataset("gretelai/synthetic_text_to_sql", split="train")

    for i in range(0, len(sql_dataset), BATCH_SIZE):
        batch = sql_dataset[i: i + BATCH_SIZE]
        texts = []
        texts.extend(batch['sql_prompt'])
        texts.extend(batch['sql_context'])
        texts.extend(batch['sql'])
        yield texts

    # --- ЭТАП 2: Английский язык ---
    # Важно: мы берем Limit меньше, чтобы FineWeb не "размыл" наши SQL токены
    print("Streaming FineWeb-Edu (sample-10BT)...")
    fw_dataset = datasets.load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True
    )

    fw_iter = iter(fw_dataset)
    current_batch = []
    limit = 200_000  # Чуть уменьшим влияние английского, нам важнее SQL

    with tqdm(total=limit, desc="FineWeb-Edu", unit="samples") as pbar:
        fw_iter = iter(fw_dataset)

        for i, item in enumerate(fw_iter):
            if i >= limit:
                break
            current_batch.append(item['text'])
            pbar.update(1)

            if len(current_batch) == BATCH_SIZE:
                yield current_batch
                current_batch = []

    if current_batch:
        yield current_batch


def train_tokenizer():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True
    )

    print(f"Start training tokenizer with vocab size {VOCAB_SIZE}...")
    tokenizer.train_from_iterator(get_training_corpus(), trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    save_path = "custom_sql_tokenizer.json"
    tokenizer.save(save_path)
    print(f"Tokenizer saved to {save_path}")

    # --- ПРОВЕРКА ---
    print("\n--- CHECKING KEYWORDS ---")
    # Проверим, стали ли ключевые слова одиночными токенами
    check_words = ["SELECT", "VARCHAR", "COUNT", "foreign"]
    for word in check_words:
        encoded = tokenizer.encode(word)
        status = "✅ Single Token" if len(encoded.ids) == 1 else f"❌ Split: {encoded.tokens}"
        print(f"Word: {word:10} -> IDs: {encoded.ids} | {status}")


if __name__ == "__main__":
    train_tokenizer()