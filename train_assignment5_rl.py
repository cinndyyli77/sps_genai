import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from assignment5_reward import format_reward

torch.manual_seed(617)
torch.set_num_threads(4)

path = "./gpt2-nectar"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
model.eval()
model.requires_grad_(False)

questions = [
    "Why do plants need sunlight?",
    "What is a library?",
    "What does a camera do?",
    "Why do people exercise?",
    "What is a map used for?",
    "How does an umbrella help?",
    "What is a calendar?",
    "Why do people recycle?",
]

# Learn one adjustment for every possible first token.
# All adjustments start at zero, so the initial policy is the original GPT-2.
bias = torch.nn.Parameter(torch.zeros(model.config.vocab_size))
optimizer = torch.optim.Adam([bias], lr=0.35)
dash_id = tokenizer.encode("-", add_special_tokens=False)[0]
batch_size = 6

print("Training started...", flush=True)
for step in range(1, 41):
    question = questions[(step - 1) % len(questions)]
    prompt = f"Question: {question}\nAnswer:"
    ids = tokenizer(prompt, return_tensors="pt").input_ids

    with torch.no_grad():
        base_logits = model(ids).logits[0, -1]

    policy = torch.softmax(base_logits + bias, dim=0)

    # Explore the rare dash often enough to see positive rewards.
    # Importance weights correct for this change in sampling probability.
    proposal = 0.5 * policy.detach()
    proposal[dash_id] += 0.5
    first = torch.multinomial(proposal, batch_size, replacement=True)
    starts = torch.cat([ids.expand(batch_size, -1), first[:, None]], dim=1)

    with torch.no_grad():
        samples = model.generate(
            starts,
            attention_mask=torch.ones_like(starts),
            do_sample=True,
            max_new_tokens=8,
            pad_token_id=tokenizer.eos_token_id,
        )

    answers = tokenizer.batch_decode(
        samples[:, ids.shape[1]:], skip_special_tokens=True
    )
    rewards = torch.tensor([format_reward(answer) for answer in answers])
    weights = policy.detach()[first] / proposal[first]

    # REINFORCE update for the first-token policy.
    loss = -(weights * rewards * policy[first].log()).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 1 or step % 5 == 0:
        print(
            f"Step {step:02d}/40 | "
            f"rewarded samples: {int(rewards.sum())}/{batch_size} | "
            f"policy P(dash): {policy[dash_id].item():.4f}",
            flush=True,
        )

torch.save(bias.detach(), "assignment5_first_token_bias.pt")
print("Training complete: assignment5_first_token_bias.pt", flush=True)
