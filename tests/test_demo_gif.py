"""The demo GIF script runs end to end on the fake MVTec folder."""

import sys
from pathlib import Path

from PIL import Image

from anomalydet import cli
from tests.test_cli import fake_mvtec  # noqa: F401 - fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_demo_gif  # noqa: E402


def test_make_demo_gif(fake_mvtec, tmp_path):  # noqa: F811
    models = tmp_path / "models"
    cli.main(["fit", "--category", "widget", "--data", str(fake_mvtec), "--models", str(models), "--coreset-ratio", "0.1"])
    out = tmp_path / "demo.gif"
    make_demo_gif.main(
        [
            "--categories",
            "widget",
            "missing",
            "--data",
            str(fake_mvtec),
            "--models",
            str(models),
            "--backend",
            "torch",
            "--out",
            str(out),
        ]  # fmt: skip
    )
    with Image.open(out) as gif:
        assert gif.n_frames == 2  # one good + one per defect type
        assert gif.size == (640, 376)
