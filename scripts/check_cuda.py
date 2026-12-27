"""Render one image per pipeline from local checkpoints, without invoking a judge."""

import argparse
import importlib
import os
from contextlib import chdir
from pathlib import Path
from tempfile import mkdtemp


def checkpoint(value):
    path = Path(value).resolve()
    if path.suffix != ".safetensors" or not path.is_file():
        raise argparse.ArgumentTypeError(f"Expected an existing .safetensors file, got {value}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdxl", type=checkpoint)
    parser.add_argument("sd3", type=checkpoint)
    args = parser.parse_args()

    # Hugging Face reads the offline switch at import time.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("SD3 needs a CUDA device with native bfloat16 support for this check")

    output = Path(mkdtemp(prefix="cuda-samples-", dir=Path.cwd()))
    print(f"Rendering with torch {torch.__version__} on {torch.cuda.get_device_name(0)} into {output}")
    for name, path in (("sdxl", args.sdxl), ("sd3", args.sd3)):
        script = importlib.import_module(f"{name}-evolve")
        settings = script.DiffusionSettings(
            guidance_scale=1, append_prompt="", negative_prompt="", diffusion_steps=8,
            width=1024, height=1024, resize_width=1024, resize_height=1024,
            scheduler="sgm_uniform", vae=None,
        )
        prompts = [{"prompt": "A blue sailboat on a lake at sunset", "seed": 42}]
        (output / name).mkdir()
        with chdir(output / name):
            image, = script.generate_images(str(path), prompts, "cuda:0", {}, settings)
        if image.size != (1024, 1024) or all(low == high for low, high in image.getextrema()):
            raise RuntimeError(f"{name} returned a blank image or unexpected dimensions")
    print("Inspect both PNGs for artifacts before promoting the candidate environment.")


if __name__ == "__main__":
    main()
