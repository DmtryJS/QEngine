#!/usr/bin/env python3
"""Prompt set for FLASH_STATS routing collection (mix RU/EN/code): writes prompts.ids (one prompt per line)."""
import sys
sys.path.insert(0, "/models/qengine/qfn_test")
from smoke import tokenizer, render

EN = [
    "Explain how a hash table works, with a short example in Python.",
    "Write a function that merges two sorted linked lists.",
    "Summarise the causes of the First World War in five bullet points.",
    "Explain the difference between TCP and UDP, and when to use each.",
    "Describe how a transformer attention layer works, step by step.",
    "Write a SQL query that finds the top 5 customers by revenue in 2026.",
    "Explain what a garbage collector does and name three strategies.",
    "Give a step-by-step plan to debug a memory leak in a C++ program.",
    "Explain the CAP theorem with a real-world example.",
    "Write a bash script that rotates log files older than 7 days.",
]
RU = [
    "Объясни, как работает DNS, и почему кэширование важно.",
    "Напиши функцию на Python, которая проверяет, является ли число простым.",
    "Кратко расскажи, почему зимой на рельсах возникает морозный туман.",
    "Объясни разницу между процессами и потоками в Linux.",
    "Напиши связный текст о истории навигации человечества.",
    "Что такое RAID и какие уровни используются на серверах?",
    "Объясни, как работает сборка мусора в Go.",
    "Опиши, как устроен протокол TLS-рукопожатия.",
    "Напиши инструкцию по настройке SSH-ключей на сервере.",
    "Перечисли плюсы и минусы микросервисов по сравнению с монолитом.",
]
CODE = [
    "Write a Python class implementing a ring buffer with push, pop and peek.",
    "Write a C++ function that reverses the bits of a uint32_t.",
    "Write a Rust function that reads a CSV file and returns rows as structs.",
    "Write a Go HTTP handler that returns JSON with a status field.",
    "Implement quicksort in Python with an iterative stack.",
    "Write a JavaScript function that debounces a callback.",
]
texts = EN + RU + CODE
tk = tokenizer()
lines = []
for t in texts:
    ids = tk.encode(render([{"role": "user", "content": t}]), add_special_tokens=False).ids
    lines.append(",".join(map(str, ids)))
open("/models/qengine/qfn_test/prompts.ids", "w").write("\n".join(lines) + "\n")
print("prompts:", len(lines), "tokens total:", sum(len(x.split(",")) for x in lines))
