import torch
from torch import nn


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 1),
        )

    def forward(self, images):
        return self.network(images).squeeze(1)


def langevin_sample(model, images, steps, generator=None):
    for _ in range(steps):
        with torch.enable_grad():
            images = images.detach().requires_grad_(True)
            energy = model(images).sum()
            gradient, = torch.autograd.grad(energy, images)

        with torch.no_grad():
            noise = torch.randn(
                images.shape, device=images.device, generator=generator
            )
            images = (images - 10.0 * gradient.clamp(-0.03, 0.03)
                      + 0.005 * noise).clamp(-1, 1)

    return images.detach()