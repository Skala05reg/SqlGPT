"""
Synthetic / controllable Text-to-SQL evaluation (SQLite).

Why this is great for a resume:
  - real "execution accuracy" (pred SQL must run and match result)
  - fully reproducible, independent of dataset quirks/dialects
  - easy to extend with more tasks

This script creates small SQLite databases in-memory, asks the model questions
with <|context|><|question|><|sql|> prompting, and checks results.
"""

import os
import time
import pickle
import re
import json
import sqlite3
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import torch
import tiktoken

from stuff import GPT, GPTConfig, CastedLinear

# -----------------------------------------------------------------------------
# Defaults (override via configurator.py flags)

ckpt_path = os.path.join("out_sql_stuff", "ckpt_ft_best.pt")
meta_path = os.path.join("data", "sql", "meta.pkl")

max_new_tokens = 200
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"

print_examples = True

# external tasks (optional)
tasks_path = "synthetic_tasks.json"
load_external_tasks = False

exec(open("configurator.py").read())

# -----------------------------------------------------------------------------


def build_sql_encoder(meta: dict):
    base = tiktoken.get_encoding("gpt2")
    special_tokens = {
        "<|endoftext|>": int(meta["eot_id"]),
        "<|context|>": int(meta["context_id"]),
        "<|question|>": int(meta["question_id"]),
        "<|sql|>": int(meta["sql_id"]),
    }
    enc = tiktoken.Encoding(
        name="gpt2_sql",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens=special_tokens,
    )
    allowed_special = set(special_tokens.keys())
    return enc, allowed_special


def load_model(ckpt_path: str, device: str, dtype: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("stuff_config", dict(vocab_size=50304, n_layer=12, n_head=6, n_embd=768, block_size=1024))
    model = GPT(GPTConfig(**cfg)).to(device)
    sd = ckpt["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(sd.items()):
        if k.startswith(unwanted_prefix):
            sd[k[len(unwanted_prefix):]] = sd.pop(k)
    model.load_state_dict(sd, strict=False)
    if "cuda" in device:
        if dtype == "bfloat16":
            model = model.bfloat16()
        elif dtype == "float16":
            model = model.half()
        for m in model.modules():
            if isinstance(m, CastedLinear):
                m.float()
    model.eval()
    return model, ckpt


def greedy_generate(model: GPT, idx: torch.Tensor, eot_id: int, max_new_tokens: int) -> torch.Tensor:
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        next_id = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
        if int(next_id.item()) == int(eot_id):
            break
    return idx


def normalize_sql(s: str) -> str:
    s = s.strip().rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


@dataclass
class Task:
    name: str
    ddl_and_seed: str
    question: str
    gold_sql: str
    tags: Optional[List[str]] = None


def run_select(conn: sqlite3.Connection, sql: str):
    cur = conn.cursor()
    cur.execute(sql.strip().rstrip(";"))
    return cur.fetchall()


def build_tasks() -> List[Task]:
    tasks: List[Task] = []

    # Task pack 1: employees
    ddl = """
CREATE TABLE employees (
  id INTEGER PRIMARY KEY,
  name TEXT,
  dept TEXT,
  age INTEGER,
  salary INTEGER
);
INSERT INTO employees VALUES
  (1,'Alice','Sales',30,100),
  (2,'Bob','Sales',41,140),
  (3,'Carol','IT',25,120),
  (4,'Dan','IT',33,160),
  (5,'Eve','HR',29,90);
""".strip()

    tasks += [
        Task(
            name="employees_avg_salary_by_dept",
            ddl_and_seed=ddl,
            question="What is the average salary for each department?",
            gold_sql="SELECT dept, AVG(salary) FROM employees GROUP BY dept;",
        ),
        Task(
            name="employees_count_over_30",
            ddl_and_seed=ddl,
            question="How many employees are older than 30?",
            gold_sql="SELECT COUNT(*) FROM employees WHERE age > 30;",
        ),
        Task(
            name="employees_max_salary_name",
            ddl_and_seed=ddl,
            question="Which employee has the highest salary? Return the name.",
            gold_sql="SELECT name FROM employees ORDER BY salary DESC LIMIT 1;",
        ),
    ]

    # Task pack 2: orders
    ddl2 = """
CREATE TABLE orders (
  id INTEGER PRIMARY KEY,
  customer TEXT,
  amount INTEGER
);
INSERT INTO orders VALUES
  (1,'Alice',50),
  (2,'Alice',70),
  (3,'Bob',40),
  (4,'Bob',10),
  (5,'Carol',90);
""".strip()

    tasks += [
        Task(
            name="orders_total_by_customer",
            ddl_and_seed=ddl2,
            question="Show total amount spent by each customer.",
            gold_sql="SELECT customer, SUM(amount) FROM orders GROUP BY customer;",
        ),
        Task(
            name="orders_top_customer",
            ddl_and_seed=ddl2,
            question="Which customer spent the most? Return the customer name.",
            gold_sql="SELECT customer FROM orders GROUP BY customer ORDER BY SUM(amount) DESC LIMIT 1;",
        ),
    ]

    return tasks


def load_tasks_from_json(path: str) -> List[Task]:
    """
    Load extra tasks from a JSON file.

    Format:
    {
      "tasks": [
        {
          "name": "my_task",
          "ddl": "CREATE TABLE ...; INSERT INTO ...;",
          "question": "....",
          "gold_sql": "SELECT ...;",
          "tags": ["join", "groupby"]  // optional
        }
      ]
    }
    """
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    out: List[Task] = []
    for t in obj.get("tasks", []):
        out.append(
            Task(
                name=str(t["name"]),
                ddl_and_seed=str(t["ddl"]),
                question=str(t["question"]),
                gold_sql=str(t["gold_sql"]),
                tags=list(t.get("tags", [])) if t.get("tags") is not None else None,
            )
        )
    return out


def prompt_token_len(enc, allowed_special, ddl: str, question: str) -> int:
    prompt = f"<|context|>{ddl}\n<|question|>{question}\n<|sql|>"
    return len(enc.encode(prompt, allowed_special=allowed_special))


def main():
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    enc, allowed_special = build_sql_encoder(meta)

    model, ckpt = load_model(ckpt_path, device, dtype)

    tasks = build_tasks()
    if load_external_tasks:
        extra = load_tasks_from_json(tasks_path)
        if extra:
            print(f"[info] loaded external synthetic tasks: {len(extra)} from {tasks_path}")
            tasks = tasks + extra
        else:
            print(f"[info] no external tasks loaded (file missing or empty): {tasks_path}")

    # Context length report (prompt must fit into model context window)
    block = int(getattr(model.config, "block_size", 1024))
    lens = [prompt_token_len(enc, allowed_special, t.ddl_and_seed, t.question) for t in tasks]
    print("\n" + "=" * 90)
    print("[context length check]")
    print(f"- model.block_size: {block}")
    print(f"- tasks: {len(tasks)}")
    print(f"- prompt_tokens: min={min(lens)} avg={sum(lens)/len(lens):.1f} max={max(lens)}")
    too_long = [(t.name, L) for t, L in zip(tasks, lens) if L > block]
    if too_long:
        print("WARNING: some prompts exceed the model context window; the model will only see the last block_size tokens:")
        for name, L in too_long[:50]:
            print(f"  - {name}: {L} tokens > {block}")
    else:
        print("OK: all prompts fit into the context window.")

    ok_exec = 0
    ok_match = 0

    t0 = time.time()
    for t in tasks:
        # prepare DB
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        for stmt in [s.strip() for s in t.ddl_and_seed.split(";") if s.strip()]:
            cur.execute(stmt)
        conn.commit()

        prompt = f"<|context|>{t.ddl_and_seed}\n<|question|>{t.question}\n<|sql|>"
        x = torch.tensor(enc.encode(prompt, allowed_special=allowed_special), dtype=torch.long, device=device)[None, :]
        with torch.no_grad():
            y = greedy_generate(model, x, meta["eot_id"], max_new_tokens=max_new_tokens)
        pred_text = enc.decode(y[0].tolist())
        # extract predicted sql (after <|sql|>)
        p = pred_text.split("<|sql|>", 1)[-1]
        p = p.split("<|endoftext|>", 1)[0].strip()
        pred_sql = p

        # execution
        pred_ok = True
        gold_ok = True
        pred_rows = None
        gold_rows = None
        try:
            gold_rows = run_select(conn, t.gold_sql)
        except Exception:
            gold_ok = False
        try:
            pred_rows = run_select(conn, pred_sql)
        except Exception:
            pred_ok = False

        if pred_ok and gold_ok:
            ok_exec += 1
            if pred_rows == gold_rows:
                ok_match += 1

        if print_examples:
            print("\n" + "=" * 90)
            print(f"[task] {t.name}")
            print(f"Q: {t.question}")
            print(f"GOLD: {t.gold_sql}")
            print(f"PRED: {pred_sql}")
            print(f"exec_ok: pred={pred_ok} gold={gold_ok}  match={pred_rows == gold_rows if pred_ok and gold_ok else None}")

        conn.close()

    dt = time.time() - t0
    n = len(tasks)
    print("\n" + "=" * 90)
    print("[summary]")
    print(f"- tasks: {n}")
    print(f"- exec_ok_rate: {ok_exec}/{n} = {ok_exec/max(1,n):.3f}")
    print(f"- exec_match_rate: {ok_match}/{n} = {ok_match/max(1,n):.3f}")
    print(f"- total_time_s: {dt:.2f}")


if __name__ == "__main__":
    main()


