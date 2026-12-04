import argparse
import logging
from pathlib import Path
import sys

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

def discover_loras(lora_dir: Path) -> dict[str, Path]:
    lora_dir = lora_dir.resolve()
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Diretório de LoRAs não encontrado: {lora_dir}")

    lora_paths = sorted(lora_dir.glob("*.safetensors"))
    if not lora_paths:
        raise FileNotFoundError(
            f"Nenhum arquivo .safetensors encontrado em: {lora_dir}"
        )

    return {lora_path.stem: lora_path for lora_path in lora_paths}


def run_benchmark(config: GenerationConfig) -> None:
    print(f"[*] Inicializar Pipeline ({config.model_id}) para Benchmark...")

    pipe = None

    try:
        config.output_benchmark_dir.mkdir(parents=True, exist_ok=True)

        if not config.benchmark_prompts:
            raise ValueError("Nenhum prompt de benchmark foi configurado.")
        if not config.benchmark_scales:
            raise ValueError("Nenhuma escala de benchmark foi configurada.")
        if not config.benchmark_epochs:
            raise ValueError("Nenhum epoch LoRA foi configurado.")
        if config.dimensions[0] % 8 != 0 or config.dimensions[1] % 8 != 0:
            raise ValueError("Largura e altura devem ser múltiplas de 8.")

        for epoch_name, lora_path in config.benchmark_epochs.items():
            if not lora_path.is_file():
                raise FileNotFoundError(
                    f"Arquivo LoRA do {epoch_name} não encontrado: {lora_path}"
                )

        device = get_mps_device()
        pipe = build_sdxl_pipeline(config, device)

        for benchmark_prompt in config.benchmark_prompts:
            validate_prompt_limit(pipe, benchmark_prompt)

        validate_prompt_limit(pipe, config.negative_prompt)

    except Exception as e:
        print(f"[!] Erro na inicialização da pipeline: {e}", file=sys.stderr)
        if pipe is not None:
            del pipe
        clear_vram()
        sys.exit(1)

    failed_epochs = []
    for epoch_name, lora_path in config.benchmark_epochs.items():
        print(f"\n==========================================")
        print(f"[*] Carregando epoch: {epoch_name}")
        print(f"==========================================")

        lora_loaded = False
        try:
            pipe.load_lora_weights(str(lora_path), adapter_name=epoch_name)
            lora_loaded = True
            
            for prompt_index, benchmark_prompt in enumerate(config.benchmark_prompts, start=1):
                for scale in config.benchmark_scales:
                    output_path = config.output_benchmark_dir / (
                        f"juggernaut_{epoch_name}_prompt_{prompt_index}_scale_{int(scale*100)}.png"
                    )
                    print(
                        f"  -> Gerando epoch: {epoch_name} | "
                        f"Prompt: {prompt_index} | Scale: {scale}"
                    )

                    image = None
                    try:
                        clear_vram()
                        pipe.set_adapters([epoch_name], adapter_weights=[scale])

                        image = pipe(
                            prompt=benchmark_prompt,
                            negative_prompt=config.negative_prompt,
                            num_inference_steps=config.steps,
                            guidance_scale=config.guidance_scale,
                            width=config.dimensions[0],
                            height=config.dimensions[1],
                            generator=torch.Generator(device="cpu").manual_seed(
                                config.benchmark_seed
                            ),
                        ).images[0]

                        image.save(output_path)
                        print(f"[✓] Imagem salva: {output_path}")
                    finally:
                        if image is not None:
                            del image
                        clear_vram()

        except Exception as e:
            print(f"[!] Erro durante o teste da {epoch_name}: {e}", file=sys.stderr)
            failed_epochs.append(epoch_name)
            clear_vram()
        finally:
            if lora_loaded:
                pipe.unload_lora_weights()
            clear_vram()
            print("[INFO] Memória liberada.")

    del pipe
    clear_vram()
    print("[INFO] Memória liberada.")
    if failed_epochs:
        print(
            f"[!] Benchmark concluído com falhas nos epochs: {', '.join(failed_epochs)}",
            file=sys.stderr,
        )
        sys.exit(1)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa benchmark com prompts de um personagem.",
    )
    parser.add_argument("--character-name", default="character")
    parser.add_argument("--prompts-csv", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=3)
    args = parser.parse_args()

    if args.max_prompts < 1:
        parser.error("--max-prompts deve ser maior que zero.")

    prompt_configs = load_prompts(args.prompts_csv)
    benchmark_prompts = tuple(
        prompt.text for prompt in prompt_configs[:args.max_prompts]
    )
    benchmark_epochs = discover_loras(args.lora_dir)
    config = GenerationConfig(
        name=args.character_name,
        prompt_configs=prompt_configs,
        benchmark_prompts=benchmark_prompts,
        lora_dir=args.lora_dir,
        benchmark_epochs=benchmark_epochs,
        output_benchmark_dir=Path("output") / "benchmark" / args.character_name,
    )
    run_benchmark(config)

if __name__ == "__main__":
    main()
