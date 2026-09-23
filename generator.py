import logging
import sys
import torch
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from diffusers.utils import logging as diffusers_logging
from config import GenerationConfig
from pathlib import Path
from utils import clear_vram, get_mps_device, validate_prompt_limit

diffusers_logging.set_verbosity_error()
logging.getLogger("diffusers").setLevel(logging.ERROR)

def build_pipeline(config: GenerationConfig, device: torch.device) -> StableDiffusionXLPipeline:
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
        timestep_spacing="leading"
    )

    pipe.enable_model_cpu_offload(device=device)

    pipe.enable_attention_slicing(slice_size="auto")

    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    return pipe

def generate_character(config: GenerationConfig) -> None:
    device = get_mps_device()
    pipe = None

    try:
        pipe = build_pipeline(config, device)

        validate_prompt_limit(pipe, config.negative_prompt)

        if config.dimensions[0] % 8 != 0 or config.dimensions[1] % 8 != 0:
            raise ValueError("Largura e altura devem ser múltiplas de 8.")

        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        output_path = Path(config.output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        for index, prompt_config in enumerate(config.prompt_configs, start=1):
            validate_prompt_limit(pipe, prompt_config.text)
            print(
                f"[INFO] Gerando imagem {index}/{len(config.prompt_configs)}: "
                f"{prompt_config.description}"
            )

            with torch.inference_mode():
                output = pipe(
                    prompt=prompt_config.text,
                    negative_prompt=config.negative_prompt,
                    width=config.dimensions[0],
                    height=config.dimensions[1],
                    num_inference_steps=config.steps,
                    guidance_scale=config.guidance_scale,
                    generator=generator,
                )

            image = output.images[0]
            image_path = output_path / f"{index}.png"
            image.save(image_path)
            description_path = image_path.with_suffix(".txt")
            description_path.write_text(
                prompt_config.description,
                encoding="utf-8",
            )
            print(f"[SUCESSO] Imagem salva em: {image_path}")

    except Exception as e:
        print(f"[ERRO] Falha durante a geração: {str(e)}")
        sys.exit(1)
    finally:
        if pipe is not None:
            del pipe
        clear_vram()
        print("[INFO] Memória liberada.")

def main() -> None:
    config = GenerationConfig()
    generate_character(config)


if __name__ == "__main__":
    main()
