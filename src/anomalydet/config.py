"""Configuration objects shared by training, evaluation and serving."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PatchCoreConfig:
    """Hyper-parameters of the PatchCore model.

    Defaults follow the original paper (Roth et al., CVPR 2022) except for the
    coreset ratio: 1% instead of 10% keeps fitting fast on a CPU while staying
    close to the paper's accuracy.
    """

    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    resize: int = 256
    crop: int = 224
    coreset_ratio: float = 0.01
    projection_dim: int = 128
    blur_sigma: float = 4.0
    seed: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["layers"] = list(self.layers)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PatchCoreConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "layers" in kwargs:
            kwargs["layers"] = tuple(kwargs["layers"])
        return cls(**kwargs)
