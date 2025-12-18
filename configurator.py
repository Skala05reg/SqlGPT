"""
Minimal configurator (compatible with nanoGPT-style scripts).

Usage examples:
  python train.py --batch_size=4 --learning_rate=3e-4
  python finetune_sql.py --init_from=resume --out_dir=out --dataset=sql

Supports:
  - --key=value (recommended)
  - --key value
  - --key (sets True)
  - python script.py config.py (executes config file)
"""

import ast
import os
import sys


def _parse_value(v: str):
    # Try Python literal parsing first (numbers, bools, None, lists, dicts, strings)
    try:
        return ast.literal_eval(v)
    except Exception:
        # Fallback: keep as string
        return v


def _set_in_globals(k: str, v):
    g = globals()
    # The scripts that exec() this file expect to mutate THEIR globals, not ours.
    # When exec(open('configurator.py').read()) is used, this file runs in caller globals,
    # so globals() here is the caller scope.
    g[k] = v


argv = sys.argv[1:]

# If the user passes a .py file as the first arg, treat it as a config file.
if len(argv) >= 1 and argv[0].endswith(".py") and os.path.exists(argv[0]):
    cfg_path = argv[0]
    exec(compile(open(cfg_path, "r", encoding="utf-8").read(), cfg_path, "exec"), globals())
    argv = argv[1:]

i = 0
while i < len(argv):
    a = argv[i]
    if not a.startswith("--"):
        # ignore unknown positional args
        i += 1
        continue
    a = a[2:]
    if "=" in a:
        k, v = a.split("=", 1)
        _set_in_globals(k, _parse_value(v))
        i += 1
        continue
    # --flag or --key value
    k = a
    if (i + 1) < len(argv) and not argv[i + 1].startswith("--"):
        _set_in_globals(k, _parse_value(argv[i + 1]))
        i += 2
    else:
        _set_in_globals(k, True)
        i += 1


