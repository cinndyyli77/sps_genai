from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from helper_lib.cifar_energy import EnergyModel, langevin_sample


torch.manual_seed(42)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training Energy Model on {device}", flush=True)

dataset = datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]),
)
indices = torch.randperm(len(dataset))[:4096].tolist()
loader = DataLoader(Subset(dataset, indices), batch_size=32, shuffle=True)

model = EnergyModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
replay = torch.rand(1024, 3, 32, 32, device=device) * 2 - 1

for epoch in range(1, 6):
    total_loss = 0.0
    for real, _ in loader:
        real = real.to(device)
        batch_size = real.size(0)

        slots = torch.randperm(len(replay), device=device)[:batch_size]
        fresh = torch.rand_like(real) * 2 - 1
        restart = torch.rand(batch_size, 1, 1, 1, device=device) < 0.05
        initial = torch.where(restart, fresh, replay[slots])
        fake = langevin_sample(model, initial, steps=20)
        replay[slots] = fake

        real_energy = model(real)
        fake_energy = model(fake)
        regularizer = 0.1 * (
            real_energy.square().mean() + fake_energy.square().mean()
        )
        loss = real_energy.mean() - fake_energy.mean() + regularizer

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch}/5 | Energy loss: {total_loss / len(loader):.4f}",
          flush=True)

checkpoint = Path("cifar_energy_checkpoint.pth")
torch.save(model.state_dict(), checkpoint)
print(f"Saved checkpoint: {checkpoint}", flush=True)

model.eval()
initial = torch.rand(16, 3, 32, 32, device=device) * 2 - 1
images = langevin_sample(model, initial, steps=100)
preview = Path("outputs/cifar_energy_preview.png")
preview.parent.mkdir(parents=True, exist_ok=True)
save_image(((images + 1) / 2).cpu(), preview, nrow=4)
print(f"Saved preview: {preview}", flush=True)