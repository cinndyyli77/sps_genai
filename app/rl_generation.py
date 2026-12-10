from functools import lru_cache
from pathlib import Path

import torch
from fastapi import HTTPException
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_assignment5 import FirstTokenBias


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_rl_model():
    path = ROOT / "gpt2-nectar"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    model.eval()
    bias = torch.load(
        ROOT / "assignment5_first_token_bias.pt",
        map_location="cpu",
        weights_only=True,
    )
    return tokenizer, model, bias


@torch.inference_mode()
def generate_rl_answer(question: str, length: int) -> str:
    question = question.strip()
    if not question or length < 1:
        raise HTTPException(422, "Enter a question and a positive length.")

    tokenizer, model, bias = load_rl_model()
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]

    if prompt_length + length > model.config.n_positions:
        raise HTTPException(422, "Shorten the question or request fewer tokens.")

    output = model.generate(
        **inputs,
        max_new_tokens=length,
        do_sample=False,
        logits_processor=[FirstTokenBias(prompt_length, bias)],
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0, prompt_length:], skip_special_tokens=True
    ).strip()
