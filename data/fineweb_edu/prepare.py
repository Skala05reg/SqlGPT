import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset 

# --- НАСТРОЙКИ ---
num_proc = 8 
num_proc_load_dataset = 1

# 1. Оставляем ТОЛЬКО структурные теги
# Этих слов нет в словаре GPT-2, их добавление ОБЯЗАТЕЛЬНО.
STRUCTURAL_TOKENS = ["<|question|>", "<|context|>", "<|sql|>"]

# SQL слова НЕ трогаем. Пусть GPT-2 использует свои встроенные токены.
# Это сохранит "знания" модели о том, что значит SELECT.
TARGET_WORDS = STRUCTURAL_TOKENS 

base_enc = tiktoken.get_encoding("gpt2")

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

enc = get_custom_encoder(base_enc, TARGET_WORDS)
ALLOWED_SPECIAL = set(enc._special_tokens.keys())

if __name__ == '__main__':
    # 1. Загрузка (split='train' возвращает сразу Dataset, а не словарь)
    dataset = load_dataset(
        'HuggingFaceFW/fineweb-edu', 
        name='sample-10BT', 
        split='train', 
        num_proc=num_proc_load_dataset
    )

    # 2. ИСПРАВЛЕНИЕ: убрали ["train"], так как dataset уже является train-сплитом
    split_dataset = dataset.train_test_split(test_size=0.0005, seed=2357, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test') 

    # 3. Функция обработки
    def process(example):
        # Берем только поле 'text', остальные игнорируются
        ids = enc.encode(example['text'], allowed_special=ALLOWED_SPECIAL)
        
        # Вот здесь происходит РАЗДЕЛЕНИЕ текстов (добавляем 50256 в конец)
        ids.append(enc.eot_token) 
        
        out = {'ids': ids, 'len': len(ids)}
        return out

    # 4. Токенизация
    tokenized = split_dataset.map(
        process,
        # Удаляем все исходные колонки, чтобы не тащить мусор (url, id и т.д.)
        remove_columns=dataset.column_names, 
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    # 5. Запись в bin файлы
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        dtype = np.uint16 
        
        if enc.max_token_value >= 65535: dtype = np.uint32

        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        total_batches = 1024

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()