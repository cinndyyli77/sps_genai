from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from helper_lib.model import DiffusionModel, UNet, offset_cosine_diffusion_schedule
from helper_lib.trainer import train_diffusion


torch.manual_seed(42)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on {device}", flush=True)

dataset = datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor(),
)

indices = torch.randperm(len(dataset))[:4096].tolist()
training_set = Subset(dataset, indices)
train_loader = DataLoader(training_set, batch_size=32, shuffle=True)

model = DiffusionModel(
    UNet(image_size=32, num_channels=3),
    offset_cosine_diffusion_schedule,
).to(device)

# Map pixels from [0, 1] to [-1, 1] during training.
model.set_normalizer(mean=0.5, std=0.5)
optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.001)

train_diffusion(
    model,
    train_loader,
    nn.MSELoss(),
    optimizer,
    device=device,
    epochs=5,
)

checkpoint_path = Path("cifar_diffusion_checkpoint.pth")
torch.save(model.state_dict(), checkpoint_path)
print(f"Saved checkpoint: {checkpoint_path}", flush=True)

model.eval()
images = model.generate(num_images=16, diffusion_steps=50)
preview_path = Path("outputs/cifar_diffusion_preview.png")
preview_path.parent.mkdir(parents=True, exist_ok=True)
save_image(images.cpu(), preview_path, nrow=4)
print(f"Saved preview: {preview_path}", flush=True)
