import torch
from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline

from config import GenerationConfig


def build_sdxl_pipeline(
    config: GenerationConfig,
    device: torch.device,
) -> StableDiffusionXLPipeline:
    """Carrega o pipeline com otimizações extremas de memória para 8GB M1."""
    print(f"[INFO] Carregando modelo SDXL '{config.model_id}' em float16...")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        config.model_id,
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        token=config.hf_token,
    )

    pipe.vae.to(dtype=torch.float16)

    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="leading",
    )

    pipe = pipe.to(device)

    if device.type == "cuda":
        pipe.enable_model_cpu_offload(device=device)
    pipe.enable_attention_slicing(slice_size="auto")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    return pipe
