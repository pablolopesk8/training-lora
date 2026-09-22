import gc
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent
SD_SCRIPTS_PATH = ROOT / "sd-scripts" / "train_network.py"
CONFIG_PATH = ROOT / "src" / "config.toml"


def check_sd_scripts():
    if not SD_SCRIPTS_PATH.exists():
        raise FileNotFoundError(
            "Pasta 'sd-scripts' não encontrada na raiz do projeto. "
            "Execute: git clone https://github.com/kohya-ss/sd-scripts.git"
        )
    return SD_SCRIPTS_PATH


def check_config_file():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo de configuração não encontrado: '{CONFIG_PATH}'. "
            "Verifique se o arquivo existe em src/config.toml."
        )
    return CONFIG_PATH


def cleanup_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def build_training_command():
    script_path = check_sd_scripts()
    check_config_file()

    accelerate_bin = shutil.which("accelerate")
    if accelerate_bin:
        return [
            accelerate_bin,
            "launch",
            "--num_cpu_threads_per_process",
            "1",
            str(script_path),
            "--config_file",
            str(CONFIG_PATH),
        ]

    return [
        sys.executable,
        str(script_path),
        "--config_file",
        str(CONFIG_PATH),
    ]


def run_training():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS não está disponível neste ambiente.")

    cleanup_memory()
    print("-> Iniciando treinamento da LoRA...")

    cmd = build_training_command()
    print(f"-> Comando: {' '.join(cmd)}")

    try:
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        print("-> Sucesso! LoRA gerada em ./training_output/")
    except subprocess.CalledProcessError as exc:
        print(f"[ERRO] Falha na execução do treino: código {exc.returncode}")
        raise SystemExit(exc.returncode) from exc
    finally:
        cleanup_memory()


if __name__ == "__main__":
    run_training()
