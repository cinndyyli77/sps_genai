import json
import random
from pathlib import Path

from datasets import load_dataset

nectar = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)

examples = []
seen_prompts = set()

for row in nectar:
    if row["turns"] != 1 or not row["good_natured"]:
        continue

    prompt = row["prompt"].strip()
    best_answer = min(row["answers"], key=lambda item: item["rank"])
    answer = best_answer["answer"].strip()

    if not prompt or not answer or prompt in seen_prompts:
        continue

    seen_prompts.add(prompt)
    examples.append({"prompt": prompt, "answer": answer})

    if len(examples) == 100:
        break

if len(examples) < 100:
    raise RuntimeError("Could not collect 100 usable Nectar examples.")

random.Random(42).shuffle(examples)

output_dir = Path("data") / "nectar"
output_dir.mkdir(parents=True, exist_ok=True)

for filename, rows in [("train.jsonl", examples[:80]), ("test.jsonl", examples[80:])]:
    path = output_dir / filename
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} examples to {path}")