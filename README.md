# SPS GenAI API (APAN 5400)
Author: Xinying (Cindy) Li

A FastAPI server for the models built in the APAN 5400 assignments and activities.
Assignment 5 adds `POST /generate_with_rl`, which answers a question with
the RL-post-trained GPT-2 NECTAR model. Its answers start with `"- "`.

## 1. Get the code and model weights
The fine-tuned GPT-2 weights (`gpt2-nectar/model.safetensors`, 475 MB)
are stored with Git LFS. Install Git LFS before cloning:

    git lfs install
    git clone https://github.com/cinndyyli77/sps_genai.git
    cd sps_genai
    git lfs pull

Check that the weights were downloaded. The file should be about 475 MB,
not a 134-byte pointer file:

    ls -lh gpt2-nectar/model.safetensors

## 2. Build and run with Docker
Run these commands from the repository root with Docker running:

    docker build -t assignment5-rl .
    docker run --rm -p 8005:8000 assignment5-rl

Swagger UI: http://127.0.0.1:8005/docs

## 3. Test the Assignment 5 endpoint
In a second terminal:

    curl -X POST http://127.0.0.1:8005/generate_with_rl \
      -H "Content-Type: application/json" \
      -d '{"start_word": "What does a thermometer measure?", "length": 50}'

`start_word` is the question. `length` is the number of new tokens.
The response is JSON: `{"generated_text": "- ..."}`.

## Assignment 5: Post-training with RL
Target format: the answer starts with a dash followed by a space.
The reward (`assignment5_reward.py`) is 1 if the stripped answer starts
with `"- "` and 0 otherwise.

Method: REINFORCE. The fine-tuned GPT-2 NECTAR weights stay frozen.
The trainable parameter is a bias vector added to the logits of the first
generated token, one value per vocabulary token (50,257). It starts at
zero, so the initial policy is the original model. Training runs 40 steps
with 6 samples per step on 8 training questions, using Adam with learning
rate 0.35. To find rewarded samples early, the first token is drawn from a
50/50 mix of the policy and the dash token. Importance weights correct for
this change in sampling.

Files:
- `assignment5_reward.py`: reward function
- `train_assignment5_rl.py`: RL training; writes `assignment5_first_token_bias.pt`
- `evaluate_assignment5.py`: compares the model before and after RL on
  3 held-out questions; output in `assignment5_eval_results.txt`
- `app/rl_generation.py`: inference for `/generate_with_rl`

To retrain and re-evaluate (needs Python with `torch` and `transformers`):

    python train_assignment5_rl.py
    python evaluate_assignment5.py

Retraining replaces `assignment5_first_token_bias.pt`.
The included file allows inference without retraining.

## All endpoints
| Endpoint | Assignment | Input |
|---|---|---|
| `GET /` | 2 | none |
| `POST /predict` | 2 | image file (CIFAR-10 CNN classifier) |
| `POST /generate_with_rnn` | Module 7 | `start_word`, `length` |
| `POST /generate_with_llm` | Module 9 | `start_word`, `length` |
| `POST /generate_with_rl` | 5 | `start_word`, `length` |
| `POST /generate_mnist` | 3 | `num_samples`, `seed` |
| `POST /generate_diffusion` | 4 | `num_samples`, `seed` (needs `cifar_diffusion_checkpoint.pth`) |
| `POST /generate_energy` | 4 | `num_samples`, `seed` (needs `cifar_energy_checkpoint.pth`) |
