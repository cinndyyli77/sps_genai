import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "openai-community/gpt2"
DATA_DIR = Path("data/nectar")
OUTPUT_DIR = Path("gpt2-nectar")

torch.manual_seed(42)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token


def read_examples(filename):
    examples = []
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            prompt_ids = tokenizer.encode(
                row["prompt"], add_special_tokens=False
            )[-96:]
            answer_ids = tokenizer.encode(
                " " + row["answer"], add_special_tokens=False
            )
            if len(answer_ids) < 96:
                answer_ids.append(tokenizer.eos_token_id)

            answer_ids = answer_ids[:96]
            examples.append((prompt_ids, answer_ids))
    return examples


def make_batch(examples):
    inputs = []
    masks = []
    labels = []
    for prompt_ids, answer_ids in examples:
        token_ids = prompt_ids + answer_ids
        inputs.append(torch.tensor(token_ids))
        masks.append(torch.ones(len(token_ids), dtype=torch.long))
        labels.append(torch.tensor([-100] * len(prompt_ids) + answer_ids))

    return {
        "input_ids": pad_sequence(
            inputs, batch_first=True, padding_value=tokenizer.pad_token_id
        ),
        "attention_mask": pad_sequence(masks, batch_first=True, padding_value=0),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


train_loader = DataLoader(
    read_examples("train.jsonl"),
    batch_size=2,
    shuffle=True,
    collate_fn=make_batch,
)
test_loader = DataLoader(
    read_examples("test.jsonl"),
    batch_size=2,
    collate_fn=make_batch,
)

print("Loading GPT-2...", flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, use_safetensors=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

model.train()
for step, batch in enumerate(train_loader, start=1):
    optimizer.zero_grad()
    loss = model(**batch, use_cache=False).loss
    loss.backward()
    optimizer.step()

    if step == 1 or step % 10 == 0:
        print(f"Training step {step}/{len(train_loader)} | loss {loss.item():.3f}", flush=True)

model.eval()
total_loss = 0.0
total_tokens = 0
with torch.no_grad():
    for batch in test_loader:
        loss = model(**batch, use_cache=False).loss.item()
        answer_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        total_loss += loss * answer_tokens
        total_tokens += answer_tokens

print(f"Test loss: {total_loss / total_tokens:.3f}")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Saved model and tokenizer to {OUTPUT_DIR}")