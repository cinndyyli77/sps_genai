import io
import math
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from torchvision.utils import save_image

from helper_lib.cifar_energy import EnergyModel, langevin_sample
from helper_lib.model import DiffusionModel, UNet, offset_cosine_diffusion_schedule


router = APIRouter(tags=["CIFAR-10 Image Generation"])
PROJECT_DIR = Path(__file__).resolve().parents[1]


class CIFARGenerationRequest(BaseModel):
    num_samples: int = Field(default=4, ge=1, le=16)
    seed: int = Field(default=42, ge=0, le=2147483647)


def read_checkpoint(filename, training_script):
    path = PROJECT_DIR / filename
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Checkpoint missing. Run {training_script} first.",
        )
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=1)
def load_diffusion():
    model = DiffusionModel(
        UNet(image_size=32, num_channels=3),
        offset_cosine_diffusion_schedule,
    )
    model.load_state_dict(
        read_checkpoint("cifar_diffusion_checkpoint.pth", "train_cifar_diffusion.py")
    )
    model.set_normalizer(mean=0.5, std=0.5)
    return model.eval()


@lru_cache(maxsize=1)
def load_energy():
    model = EnergyModel()
    model.load_state_dict(
        read_checkpoint("cifar_energy_checkpoint.pth", "train_cifar_energy.py")
    )
    return model.eval()


def png_response(images):
    buffer = io.BytesIO()
    save_image(
        images.clamp(0, 1),
        buffer,
        format="PNG",
        nrow=math.ceil(math.sqrt(images.size(0))),
    )
    return Response(content=buffer.getvalue(), media_type="image/png")


@router.post(
    "/generate_diffusion",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Diffusion image grid"}},
)
def generate_diffusion(request: CIFARGenerationRequest):
    model = load_diffusion()
    generator = torch.Generator().manual_seed(request.seed)
    noise = torch.randn(request.num_samples, 3, 32, 32, generator=generator)
    images = model.reverse_diffusion(noise, diffusion_steps=50)
    return png_response(model.denormalize(images))


@router.post(
    "/generate_energy",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Energy model image grid"}},
)
def generate_energy(request: CIFARGenerationRequest):
    model = load_energy()
    generator = torch.Generator().manual_seed(request.seed)
    initial = torch.rand(request.num_samples, 3, 32, 32, generator=generator) * 2 - 1
    images = langevin_sample(model, initial, steps=100, generator=generator)
    return png_response((images + 1) / 2)