import tiktoken
from datasets import load_dataset, concatenate_datasets
import torch
import os
import numpy as np
import pickle

# --- 1. ГЛОБАЛЬНЫЕ ОПРЕДЕЛЕНИЯ (Должны быть доступны всем процессам) ---

# Твоя настройка токенизатора
STRUCTURAL_TOKENS = ["<|question|>", "<|context|>", "<|sql|>"]
TARGET_WORDS = STRUCTURAL_TOKENS

def get_custom_encoder(base_enc, target_words):
    # Логика та же: добавляем только то, чего реально нет
    next_id = base_enc.max_token_value + 1 
    tokens_to_add = []
    
    for word in target_words:
        # Для структурных тегов проверка формальна, но полезна
        ids = base_enc.encode(word)
        # Если слово разбивается (а теги <|...|> точно разобьются на символы), добавляем
        if len(ids) > 1 or (word.startswith("<|") and word.endswith("|>")):
            tokens_to_add.append(word)

    if not tokens_to_add:
        return base_enc

    new_special_tokens = {'<|endoftext|>': 50256}
    for word in tokens_to_add:
        new_special_tokens[word] = next_id
        next_id += 1
        
    print(f"Добавлены новые токены: {new_special_tokens}")

    custom_enc = tiktoken.Encoding(
        name="gpt2_custom",
        pat_str=base_enc._pat_str,
        mergeable_ranks=base_enc._mergeable_ranks,
        special_tokens=new_special_tokens
    )
    return custom_enc

try:
    base_enc = tiktoken.get_encoding("gpt2")
    enc = get_custom_encoder(base_enc, TARGET_WORDS) 
    ALLOWED_SPECIAL = set(enc._special_tokens.keys())
except:
    pass # Обработка ошибок если нужно

# Функции форматирования
def format_gretel(example):
    text = (
        f"<|context|>{example['sql_context']}"
        f"<|question|>{example['sql_prompt']}"
        f"<|sql|>{example['sql']}<|endoftext|>"
    )
    return {"text": text}

def format_kaxap(example):
    text = (
        f"<|context|>{example['create_table_statement']}"
        f"<|question|>{example['question']}"
        f"<|sql|>{example['sql_query']}<|endoftext|>"
    )
    return {"text": text}

def filter_and_tokenize(example):
    ids = enc.encode(example['text'], allowed_special=ALLOWED_SPECIAL)
    return {"input_ids": ids, "length": len(ids)}

def export_to_bin_with_index(dataset, filename, index_prefix, dtype=np.uint16):
    """
    Exports a dataset of variable-length token sequences into:
      - filename: flat token stream (uint16)
      - {index_prefix}_offsets.npy: start offset of each example in the flat stream (int64)
      - {index_prefix}_lengths.npy: length of each example (int32)

    This allows fine-tuning without chopping/packing examples.
    """
    print(f"Writing {filename}...")
    # Use precomputed lengths column (already computed during tokenization)
    lengths = np.array(dataset["length"], dtype=np.int32)
    offsets = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        offsets[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
    total_tokens = int(offsets[-1] + lengths[-1]) if len(lengths) > 0 else 0
    print(f"Total tokens in {filename}: {total_tokens}")

    arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(total_tokens,))
    idx = 0
    # Write in chunks to avoid RAM blowup
    batch_size = 1000
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i: i + batch_size]["input_ids"]
        batch_arr = np.concatenate(batch).astype(dtype, copy=False)
        arr[idx: idx + len(batch_arr)] = batch_arr
        idx += len(batch_arr)

    arr.flush()
    np.save(f"{index_prefix}_offsets.npy", offsets)
    np.save(f"{index_prefix}_lengths.npy", lengths)
    print(f"Saved {filename}")
    print(f"Saved {index_prefix}_offsets.npy / {index_prefix}_lengths.npy")

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    print("Загрузка данных...")
    dataset_path = "./pg-wikiSQL-sql-instructions-80k"
    if os.path.exists(dataset_path):
        ds_kaxap = load_dataset(dataset_path, split="train+validation+test")
    else:
        ds_kaxap = load_dataset("kaxap/pg-wikiSQL-sql-instructions-80k", split="train+validation+test")
        
    ds_gretel = load_dataset("gretelai/synthetic_text_to_sql", split="train+test")

    # 2. Форматирование
    ds_gretel = ds_gretel.map(format_gretel, remove_columns=ds_gretel.column_names)
    ds_kaxap = ds_kaxap.map(format_kaxap, remove_columns=ds_kaxap.column_names)
    
    full_dataset = concatenate_datasets([ds_gretel, ds_kaxap])

    print("Токенизация с мультипроцессингом...")
    tokenized_dataset = full_dataset.map(
        filter_and_tokenize, 
        remove_columns=["text"], 
        num_proc=1  # Windows сможет создать процессы корректно
    )

    # Фильтрация и сортировка
    tokenized_dataset = tokenized_dataset.filter(lambda x: x['length'] <= 1024)
    tokenized_dataset = tokenized_dataset.sort("length")
    
    print(f"Готово! Размер: {len(tokenized_dataset)}")
    split_dataset = tokenized_dataset.train_test_split(test_size=0.01, seed=2357, shuffle=True)
    train_dataset = split_dataset['train']
    val_dataset = split_dataset['test']
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    dtype = np.uint16 
    os.makedirs('data/sql', exist_ok=True)

    # Export with example boundaries (for finetuning without slicing/packing)
    export_to_bin_with_index(train_dataset, 'data/sql/train.bin', 'data/sql/train', dtype)
    export_to_bin_with_index(val_dataset, 'data/sql/val.bin', 'data/sql/val', dtype)

    # Store useful token ids for training-time masking
    def _single_id(s: str) -> int:
        ids = enc.encode(s, allowed_special=ALLOWED_SPECIAL)
        assert len(ids) == 1, f"Expected single token for {s}, got ids={ids}"
        return int(ids[0])

    meta = {
        "vocab_size": int(enc.n_vocab),
        "eot_id": _single_id("<|endoftext|>"),
        "question_id": _single_id("<|question|>"),
        "context_id": _single_id("<|context|>"),
        "sql_id": _single_id("<|sql|>"),
    }
    with open("data/sql/meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print("Все готово к обучению!")