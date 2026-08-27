import gc
import logging
import sys
import torch
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from diffusers.utils import logging as diffusers_logging
from config import GenerationConfig
from pathlib import Path

diffusers_logging.set_verbosity_error()
logging.getLogger("diffusers").setLevel(logging.ERROR)

def get_mps_device() -> torch.device:
    """Valida e retorna o dispositivo MPS (Metal Performance Shaders)."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS não está disponível.")
    return torch.device("mps")

def clear_vram() -> None:
    """Executa limpeza explícita da RAM/VRAM unificada no macOS."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

def validate_prompt_limit(pipe: StableDiffusionXLPipeline, prompt: str) -> None:
    """
    Valida rigorosamente a contagem de tokens nos dois Tokenizers do SDXL.
    Se exceder o limite rígido de 77 tokens, emite alerta e encerra a execução.
    """
    tokens_1 = pipe.tokenizer(prompt)["input_ids"]
    tokens_2 = pipe.tokenizer_2(prompt)["input_ids"]
    
    len_1 = len(tokens_1)
    len_2 = len(tokens_2)

    limit_1 = pipe.tokenizer.model_max_length
    limit_2 = pipe.tokenizer_2.model_max_length

    print(f"[INFO] Contagem Tokenizer 1 (CLIP L/14): {len_1}/{limit_1} tokens")
    print(f"[INFO] Contagem Tokenizer 2 (OpenCLIP bigG/14): {len_2}/{limit_2} tokens")

    if len_1 > limit_1 or len_2 > limit_2:
        print("\n" + "=" * 60)
        print("[ALERTA CRÍTICO] Limite de tokens excedido!")
        print(f"-> Tokenizer 1: {len_1} tokens (Limite: {limit_1})")
        print(f"-> Tokenizer 2: {len_2} tokens (Limite: {limit_2})")
        print("Ajuste o prompt para remover caracteres/palavras excedentes.")
        print("=" * 60 + "\n")
        raise ValueError("LIMITE DE TOKENS EXCEDIDO")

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

        for index, prompt_config in enumerate(config.prompts, start=1):
            validate_prompt_limit(pipe, prompt_config.text)
            print(
                f"[INFO] Gerando imagem {index}/{len(config.prompts)}: "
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
                f"sk_marcy {prompt_config.description}",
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
