import torch
import tiktoken
import os
import sys

# Импортируем ВАШУ архитектуру модели
# (Предполагается, что вы выполнили Шаг 1 и добавили if __name__ == "__main__":)
from stuff import GPT, GPTConfig

# --- Настройки ---
ckpt_path = 'logs/824b24d2-9620-42c8-81a5-ab416fcb5b76/state_step030000.pt' # Путь к вашей обученной модели
num_samples = 5
max_new_tokens = 200
temperature = 0.8
top_k = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Конфигурация (берем из stuff.py вручную, т.к. в файле её нет) ---
# Значения взяты из вашего stuff.py (строки 318-319 и класс GPTConfig)
config = GPTConfig(
    vocab_size=50304,
    n_layer=12,
    n_head=6,
    n_embd=768,
    block_size=1024
)

# --- Загрузка модели ---
print(f"Загрузка кастомной модели из {ckpt_path}...")
model = GPT(config)

# Загружаем веса
checkpoint = torch.load(ckpt_path, map_location=device)
state_dict = checkpoint['model'] # В stuff.py ключ называется 'model'

# Чистка ключей (убираем _orig_mod. если модель была скомпилирована)
unwanted_prefix = '_orig_mod.'
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

# --- Токенизатор ---
enc = tiktoken.get_encoding("gpt2")
decode = lambda l: enc.decode(l)

# --- Генерация ---
# Стартуем с токена конца текста (50256) или новой строки, так как это unconditional generation
start_ids = [50256] 
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

print("--- Начало генерации ---\n")
with torch.no_grad():
    for k in range(num_samples):
        # Используем метод generate из ВАШЕГО класса GPT
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        
        # Декодируем (пропускаем спецтокены, если нужно)
        output_text = decode(y[0].tolist())
        
        print(f"Итерация {k+1}:")
        print(output_text[13:])
        print("-" * 50)
        