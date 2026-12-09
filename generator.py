import argparse
import logging
import sys
from pathlib import Path

import torch
from diffusers.utils import logging as diffusers_logging
from config import GenerationConfig, load_prompts
from utils import (
    build_sdxl_pipeline,
    clear_vram,
    get_mps_device,
    validate_prompt_limit,
)

diffusers_logging.set_verbosity_error()
logging.getLogger("diffusers").setLevel(logging.ERROR)

def generate_character(
    config: GenerationConfig,
    num_images: int = 20,
    is_test: bool = False,
) -> None:
    pipe = None

    try:
        if num_images < 1:
            raise ValueError("A quantidade de imagens deve ser maior que zero.")
        if not config.prompt_configs:
            raise ValueError("Nenhum prompt foi configurado.")

        device = get_mps_device()
        pipe = build_sdxl_pipeline(config, device)

        validate_prompt_limit(pipe, config.negative_prompt)

        if config.dimensions[0] % 8 != 0 or config.dimensions[1] % 8 != 0:
            raise ValueError("Largura e altura devem ser múltiplas de 8.")

        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        output_path = Path(config.output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        if is_test:
            for prompt_config in config.prompt_configs:
                validate_prompt_limit(pipe, prompt_config.text)
            print(
                "[TESTE] Pipeline e prompts validados; geração de imagens ignorada."
            )
            return

        for index in range(num_images):
            prompt_config = config.prompt_configs[index % len(config.prompt_configs)]
            validate_prompt_limit(pipe, prompt_config.text)
            print(
                f"[INFO] Gerando imagem {index + 1}/{num_images}: "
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
            image_path = output_path / f"{index + 1}.png"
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
    parser = argparse.ArgumentParser(
        description="Gera imagens SDXL a partir de um CSV de prompts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--character-name", default="character")
    parser.add_argument(
        "--model-id",
        default=GenerationConfig().model_id,
        help="ID ou caminho local do modelo SDXL.",
    )
    parser.add_argument(
        "--prompts-csv",
        type=Path,
        default=Path("prompts/sk_marcy/prompts.csv"),
        help="Arquivo CSV que contém os prompts.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=20,
        help="Quantidade de imagens a gerar.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--is-test",
        "--is_test",
        action="store_true",
        help="Carrega e valida o pipeline sem gerar imagens.",
    )
    args = parser.parse_args()

    prompt_configs = load_prompts(args.prompts_csv)
    output_dir = args.output_dir or Path("output") / args.character_name
    config = GenerationConfig(
        model_id=args.model_id,
        name=args.character_name,
        prompt_configs=prompt_configs,
        output_path=str(output_dir),
    )
    generate_character(
        config,
        num_images=args.num_images,
        is_test=args.is_test,
    )


if __name__ == "__main__":
    main()
