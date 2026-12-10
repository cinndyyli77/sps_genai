from functools import lru_cache
from pathlib import Path
from threading import Lock

import spacy
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.cifar_api import router as cifar_router
from app.mnist_api import router as mnist_router
from app.rnn_model import LSTMTextGenerator


app = APIRouter()
app.include_router(mnist_router)
app.include_router(cifar_router)

nlp = spacy.load("en_core_web_md")

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned "
    "and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

rnn_model = LSTMTextGenerator(corpus)

MODEL_DIR = Path(__file__).resolve().parent.parent / "gpt2-nectar"
model_load_lock = Lock()


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


@app.post("/generate_with_rnn")
def generate_with_rnn(request: TextGenerationRequest):
    generated_text = rnn_model.generate_text(
        request.start_word,
        request.length,
    )
    return {"generated_text": generated_text}


@lru_cache(maxsize=1)
def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True)
    model.eval()
    return tokenizer, model


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    question = request.start_word.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Enter a question in start_word.")
    if not 1 <= request.length <= 128:
        raise HTTPException(status_code=422, detail="length must be between 1 and 128.")

    with model_load_lock:
        tokenizer, model = load_llm()

    prompt = f"Human: {question}\n\nAssistant:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)[-96:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=request.length,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer_ids = output_ids[0, input_ids.shape[1]:]
    generated_text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    return {"generated_text": generated_text}

from app.rl_generation import generate_rl_answer


@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):
    answer = generate_rl_answer(request.start_word, request.length)
    return {"generated_text": answer}
