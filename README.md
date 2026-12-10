# sps_genai — CNN Image Classifier API

FastAPI app that combines the Assignment 1 text endpoints with an Assignment 2 CNN image classifier trained on CIFAR-10.

## CNN architecture (`helper_lib/model.py`)

| Layer | Output shape |
|---|---|
| Input (RGB) | 64 × 64 × 3 |
| Conv2d 16 filters, 3×3, stride 1, padding 1 + ReLU | 64 × 64 × 16 |
| MaxPool 2×2, stride 2 | 32 × 32 × 16 |
| Conv2d 32 filters, 3×3, stride 1, padding 1 + ReLU | 32 × 32 × 32 |
| MaxPool 2×2, stride 2 | 16 × 16 × 32 |
| Flatten | 8192 |
| Linear 100 + ReLU | 100 |
| Linear 10 | 10 |

## Project structure

```
main.py            FastAPI app: loads the CNN and adds /predict
app/               Assignment 1 API (bigram text generation, spaCy embeddings)
helper_lib/        model, data loader, trainer, evaluator, checkpoint utils
train_cnn.py       trains the CNN on CIFAR-10 and saves cnn_checkpoint.pth
cnn_checkpoint.pth trained model weights
Dockerfile
```

## Run with Docker

```bash
docker build -t sps_genai .
docker run -p 8000:8000 sps_genai
```

## Use the API

Classify an image (any size; it is resized to 64×64):

```bash
curl -X POST -F "file=@cat.jpg" http://localhost:8000/predict
```

Example response:

```json
{"predicted_class": 3, "predicted_label": "cat"}
```

Interactive docs: http://localhost:8000/docs

Assignment 1 endpoints are still available:

- `POST /generate` — body `{"start_word": "the", "length": 10}`
- `GET /embedding?word=apple`

## Retrain the model (optional)

```bash
python train_cnn.py --epochs 10 --lr 0.001
```
