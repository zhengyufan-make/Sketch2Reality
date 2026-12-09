"""Frozen pix2pix-Turbo and TinyCLIP. No training, no network at inference."""
import functools
import json
import os
import struct
import sys
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "upstream" / "src"))


def _load_local_half(model, path):
    """Read one tensor at a time; avoid Windows commit charges for a ~3.5 GB
    copy-on-write mmap. The local files are standard HF safetensors."""
    from accelerate.utils import set_module_tensor_to_device
    types = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
             "I64": torch.int64, "I32": torch.int32}
    expected = set(model.state_dict())
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if n > 100_000_000:
            raise ValueError(f"Invalid safetensors header: {path.name}")
        header = json.loads(f.read(n))
        data_start = f.tell()
        for key, spec in header.items():
            if key == "__metadata__" or key not in expected:
                continue
            start, end = spec["data_offsets"]
            f.seek(data_start + start)
            raw = bytearray(end - start)
            if f.readinto(raw) != len(raw):
                raise IOError(f"Incomplete tensor: {key}")
            value = torch.frombuffer(raw, dtype=types[spec["dtype"]]).view(spec["shape"])
            set_module_tensor_to_device(model, key, "cuda", value=value,
                                        dtype=torch.float16 if value.is_floating_point() else value.dtype)
            expected.remove(key)
    if expected:
        raise ValueError(f"Missing weights in {path.name}: {sorted(expected)[:3]}")
    return model.to("cuda").eval()


@functools.lru_cache(maxsize=1)
def generator():
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import AutoTokenizer, CLIPTextConfig, CLIPTextModel
    from pix2pix_turbo import Pix2Pix_Turbo, TwinConv
    from model import my_vae_encoder_fwd, my_vae_decoder_fwd

    if not torch.cuda.is_available():
        raise RuntimeError("草图生成需要 CUDA 显卡，请检查当前 PyTorch 环境。")
    base = MODELS / "sd-turbo"
    checkpoint = MODELS / "sketch_to_image_stochastic_lora.pkl"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    # Same modules/adapters and inherited forward as the official stochastic
    # sketch branch. Only initialization differs: use local weights directly
    # instead of constructing the whole model in FP32 first.
    class LocalSketch(Pix2Pix_Turbo):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
            with init_empty_weights(include_buffers=False):
                te = CLIPTextModel(CLIPTextConfig.from_pretrained(base / "text_encoder"))
                vae = AutoencoderKL.from_config(AutoencoderKL.load_config(base / "vae"))
                unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base / "unet"))
            self.text_encoder = _load_local_half(te, base / "text_encoder/model.safetensors")
            self.vae = _load_local_half(vae, base / "vae/diffusion_pytorch_model.safetensors")
            self.unet = _load_local_half(unet, base / "unet/diffusion_pytorch_model.safetensors")
            self.sched = DDPMScheduler.from_pretrained(str(base / "scheduler"), local_files_only=True)
            self.sched.set_timesteps(1, device="cuda")
            self.sched.alphas_cumprod = self.sched.alphas_cumprod.cuda()
            self.timesteps = torch.tensor([999], device="cuda", dtype=torch.long)
            vae.encoder.forward = my_vae_encoder_fwd.__get__(vae.encoder)
            vae.decoder.forward = my_vae_decoder_fwd.__get__(vae.decoder)
            for i, (a, b) in enumerate(((512,512),(256,512),(128,512),(128,256)), start=1):
                setattr(vae.decoder, f"skip_conv_{i}",
                        torch.nn.Conv2d(a, b, 1, bias=False, device="cuda", dtype=torch.float16))
            vae.decoder.ignore_skip = False
            vae.decoder.gamma = 1
            unet.conv_in = TwinConv(unet.conv_in, unet.conv_in)
            ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
            for net, name, tag in [(unet, "unet", "default"), (vae, "vae", "vae_skip")]:
                net.add_adapter(LoraConfig(r=ck[f"rank_{name}"], init_lora_weights="gaussian",
                                           target_modules=ck[f"{name}_lora_target_modules"]), adapter_name=tag)
                result = net.load_state_dict(ck[f"state_dict_{name}"], strict=False)
                if result.unexpected_keys:
                    raise ValueError(f"Unexpected {name} adapter keys: {result.unexpected_keys[:3]}")
            self.half().eval().requires_grad_(False)
    return LocalSketch()


@torch.no_grad()
def render(model, ink, prompt, seed, gamma):
    # Follow upstream inference_paired.py's RNG order, dtype and PNG quantization.
    c = torch.from_numpy(ink).expand(3, -1, -1).unsqueeze(0).to(device="cuda", dtype=torch.float16)
    torch.manual_seed(seed)
    noise = torch.randn((1, 4, ink.shape[0] // 8, ink.shape[1] // 8), device="cuda").half()
    out = model(c, prompt, deterministic=False, r=gamma, noise_map=noise)
    return to_pil_image(out[0].cpu() * 0.5 + 0.5)


@functools.lru_cache(maxsize=1)
def ranker():
    from transformers import CLIPModel, CLIPProcessor
    path = MODELS / "tinyclip"
    return (CLIPModel.from_pretrained(path, local_files_only=True).cpu().eval(),
            CLIPProcessor.from_pretrained(path, local_files_only=True))


@torch.inference_mode()
def semantic_scores(images, text):
    model, proc = ranker()
    args = proc(text=[text], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77)
    out = model(**args)  # CLIPModel returns unit-normalized image and text embeddings.
    return (out.image_embeds @ out.text_embeds.T).flatten().tolist()
