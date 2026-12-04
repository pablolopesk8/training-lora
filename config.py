import csv
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Tuple, Optional

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PromptConfig:
    text: str
    description: str


def load_prompts(csv_path: Path) -> Tuple[PromptConfig, ...]:
    csv_path = csv_path.resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo de prompts não encontrado: {csv_path}")

    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or "prompt" not in reader.fieldnames:
            raise ValueError("O CSV de prompts deve conter a coluna 'prompt'.")

        prompts = []
        for row_number, row in enumerate(reader, start=2):
            prompt = (row.get("prompt") or "").strip()
            if not prompt:
                raise ValueError(
                    f"Prompt vazio na linha {row_number} do arquivo {csv_path}."
                )
            prompts.append(
                PromptConfig(
                    text=prompt,
                    description=(row.get("caption_txt") or "").strip(),
                )
            )

    if not prompts:
        raise ValueError(f"Nenhum prompt encontrado em {csv_path}.")

    return tuple(prompts)


@dataclass(frozen=True)
class GenerationConfig:
    model_id: str = "RunDiffusion/Juggernaut-XL-v9"
    name: str = "character"

    prompt_configs: Tuple[PromptConfig, ...] = ()

    negative_prompt: str = (
        "3d render, illustration, CGI, digital painting, smooth skin, plastic skin, airbrushed, blurry, ugly, deformed, extra fingers, extra limbs, bad anatomy, bad hands, low resolution, watermark, text, loose hair, extra hair, double ponytail"
    )

    dimensions: Tuple[int, int] = (1024, 1024)

    steps: int = 30
    guidance_scale: float = 6.0
    seed: int = 22052000
    output_path: str = "./output/character"
    hf_token: Optional[str] = os.getenv("HF_TOKEN")

    lora_dir: Optional[Path] = None
    output_benchmark_dir = Path("./output/benchmark")
    benchmark_seed = 100
    benchmark_prompts: Tuple[str, ...] = ()

    benchmark_scales = (0.85,)
    benchmark_epochs: dict[str, Path] = field(default_factory=dict)
