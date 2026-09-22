import argparse
import gc
import os
import sys
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

def flush_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de inferência LoRA em SD 1.5 para Apple Silicon")
    parser.add_argument("--prompt", type=str, default="a photo of ohwx_personagem woman, cinematic lighting, photorealistic, 8k", help="Prompt de geração")
    parser.add_argument("--negative_prompt", type=str, default="deformed, bad anatomy, ugly, low quality, blurry", help="Prompt negativo")
    parser.add_argument("--lora_path", type=str, default="./output/personagem_lora.safetensors", help="Caminho do arquivo .safetensors")
    parser.add_argument("--output_dir", type=str, default="./outputs_generated", help="Diretório de saída")
    parser.add_argument("--steps", type=int, default=25, help="Passos de inferência")
    parser.add_argument("--seed", type=int, default=42, help="Seed para reproducibilidade")
    return parser.parse_args()

def main():
    args = parse_args()
    flush_memory()

    if not os.path.exists(args.lora_path):
        print(f"[ERRO] LoRA não encontrada em '{args.lora_path}'. Treine o modelo antes de rodar a inferência.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("mps")
    model_id = "runwayml/stable-diffusion-v1-5"

    print("-> Carregando pipeline SD 1.5...")
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            use_safetensors=True
        )
    except Exception as err:
        print(f"[ERRO] Falha ao carregar o modelo base: {err}", file=sys.stderr)
        sys.exit(1)

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="sde-dpmsolver++"
    )
    pipe = pipe.to(device)

    pipe.enable_attention_slicing()
    pipe.enable_vae_tiling()

    print(f"-> Acoplando pesos LoRA de {args.lora_path}...")
    pipe.load_lora_weights(args.lora_path)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    print("-> Gerando imagem...")
    with torch.inference_mode():
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=7.0,
            generator=generator
        ).images[0]

    out_path = os.path.join(args.output_dir, f"render_seed_{args.seed}.png")
    image.save(out_path)
    print(f"-> Sucesso! Imagem salva em: {out_path}")

    flush_memory()

if __name__ == "__main__":
    main()
