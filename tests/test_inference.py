"""Exercise both image generators on CPU with local, randomly initialized weights."""

import importlib
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import call, patch

import torch
from diffusers import (
    AutoencoderKL, EulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel, StableDiffusion3Pipeline, StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

sd3 = importlib.import_module("sd3-evolve")
sdxl = importlib.import_module("sdxl-evolve")


def tiny_clip_config():
    return CLIPTextConfig(
        vocab_size=4, hidden_size=16, intermediate_size=32, projection_dim=16,
        num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=8,
        bos_token_id=0, eos_token_id=1,
    )


def tiny_tokenizer():
    return CLIPTokenizer(
        vocab={"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "b</w>": 3},
        model_max_length=8,
    )


def tiny_vae():
    return AutoencoderKL(
        block_out_channels=(16,), norm_num_groups=4, sample_size=8, shift_factor=0.0,
    )


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(71)

    def check_images(self, script, pipe):
        pipe.set_progress_bar_config(disable=True)
        settings = script.DiffusionSettings(
            guidance_scale=1, append_prompt="", negative_prompt="", diffusion_steps=4,
            width=8, height=8, resize_width=8, resize_height=8, scheduler="sgm_uniform", vae=None,
        )
        prompts = [{"prompt": "a b", "seed": seed} for seed in (31, 31, 32)]
        cache = {}
        args = ("tiny.safetensors", prompts, "cpu", cache, settings)
        with patch.object(type(pipe), "from_single_file", return_value=pipe) as loader:
            images = script.generate_images(*args)
            self.assertIs(script.generate_images(*args), images)
            loader.assert_called_once()
        self.assertEqual(images[0].size, (8, 8))
        self.assertEqual(images[0].tobytes(), images[1].tobytes())
        self.assertNotEqual(images[0].tobytes(), images[2].tobytes())
        self.assertEqual(len(list(Path.cwd().glob("*.png"))), 3)

    def test_sdxl(self):
        pipe = StableDiffusionXLPipeline(
            unet=UNet2DConditionModel(
                sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
                block_out_channels=(16,), norm_num_groups=4,
                down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
                cross_attention_dim=32, attention_head_dim=2, addition_embed_type="text_time",
                addition_time_embed_dim=4, projection_class_embeddings_input_dim=6 * 4 + 16,
            ),
            vae=tiny_vae(), scheduler=EulerDiscreteScheduler(), add_watermarker=False,
            text_encoder=CLIPTextModel(tiny_clip_config()), tokenizer=tiny_tokenizer(),
            text_encoder_2=CLIPTextModelWithProjection(tiny_clip_config()), tokenizer_2=tiny_tokenizer(),
        )
        self.check_images(sdxl, pipe)

    def test_sd3(self):
        for suffix in ("", "_2"):
            CLIPTextModelWithProjection(tiny_clip_config()).save_pretrained("text_encoder" + suffix)
            tiny_tokenizer().save_pretrained("tokenizer" + suffix)

        pipe = StableDiffusion3Pipeline(
            transformer=SD3Transformer2DModel(
                sample_size=8, in_channels=4, out_channels=4, num_layers=1,
                attention_head_dim=8, num_attention_heads=2, joint_attention_dim=32,
                caption_projection_dim=16, pooled_projection_dim=32, pos_embed_max_size=8,
            ),
            vae=tiny_vae(), scheduler=FlowMatchEulerDiscreteScheduler(),
            text_encoder=None, text_encoder_2=None, text_encoder_3=None,
            tokenizer=tiny_tokenizer(), tokenizer_2=None, tokenizer_3=None,
        )
        with (
            patch.object(sd3, "SD3_MODEL_ID", str(Path.cwd())),
            patch.dict(os.environ, {"USE_HUB_KERNELS": "YES"}),
        ):
            self.check_images(sd3, pipe)
        self.assertFalse(pipe.text_encoder.use_kernels)
        self.assertFalse(pipe.text_encoder_2.use_kernels)

    def test_sd3_kernel_opt_in(self):
        with patch("sys.argv", ["sd3-evolve.py", "models.yaml"]):
            self.assertFalse(sd3.parse_arguments().use_hub_kernels)
        with (
            patch("sys.argv", ["sd3-evolve.py", "models.yaml", "--use-hub-kernels"]),
            patch.object(sd3, "is_kernels_available", return_value=True),
        ):
            args = sd3.parse_arguments()
        with (
            patch.object(StableDiffusion3Pipeline, "from_single_file"),
            patch.object(CLIPTokenizer, "from_pretrained"),
            patch.object(CLIPTextModelWithProjection, "from_pretrained") as load,
        ):
            sd3.generate_images("tiny.safetensors", [], "cpu", {}, args)
        self.assertEqual(load.call_args_list, [
            call(sd3.SD3_MODEL_ID, subfolder=part, use_kernels=True)
            for part in ("text_encoder", "text_encoder_2")
        ])

    def test_sd3_rejects_missing_kernel_package_before_loading_models(self):
        with (
            patch("sys.argv", ["sd3-evolve.py", "models.yaml", "--use-hub-kernels"]),
            patch.object(sd3, "is_kernels_available", return_value=False),
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as error,
        ):
            sd3.parse_arguments()
        self.assertEqual(error.exception.code, 2)
