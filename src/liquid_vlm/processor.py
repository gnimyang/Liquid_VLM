from __future__ import annotations

from pathlib import Path

from PIL import Image
from torchvision import transforms


class VLMProcessor:
    def __init__(self, image_size: int) -> None:
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def load_image(self, path: str | Path):
        image = Image.open(path).convert("RGB")
        return self.image_transform(image)
