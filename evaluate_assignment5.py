import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor
from assignment5_reward import format_reward


class FirstTokenBias(LogitsProcessor):
    def __init__(self, prompt_length, bias):
        self.prompt_length = prompt_length
        self.bias = bias

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_length:
            return scores + self.bias.to(scores)
        return scores


def main():
    path = "./gpt2-nectar"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    model.eval()
    bias = torch.load(
        "assignment5_first_token_bias.pt",
        map_location="cpu",
        weights_only=True,
    )

    questions = [
        "What is a rainbow?",
        "Why do people use a budget?",
        "What does a thermometer measure?",
    ]
    totals = {"Before RL": 0, "After RL": 0}

    for question in questions:
        print(f"\nQuestion: {question}")
        prompt = f"Question: {question}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt")
        prompt_length = inputs["input_ids"].shape[1]

        for label in totals:
            processors = []
            if label == "After RL":
                processors = [FirstTokenBias(prompt_length, bias)]

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=40,
                    do_sample=False,
                    logits_processor=processors,
                    pad_token_id=tokenizer.eos_token_id,
                )

            answer = tokenizer.decode(
                output[0, prompt_length:], skip_special_tokens=True
            ).strip()
            score = int(format_reward(answer))
            totals[label] += score
            print(f"{label} (format score {score}): {answer}")

    print("\nHeld-out format matches")
    for label, total in totals.items():
        print(f"{label}: {total}/{len(questions)}")


if __name__ == "__main__":
    main()
