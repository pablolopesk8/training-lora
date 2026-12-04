import argparse
import shutil
from pathlib import Path

from PIL import Image, ImageOps


class DatasetPreparer:
    """
    Padroniza e ajusta o dataset de imagens para 1024x1024 (padrão SDXL),
    preservando os arquivos de legenda .txt sincronizados.
    """
    def __init__(self, target_size: int = 1024):
        self.target_size = (target_size, target_size)

    def process_image(self, img_path: Path, output_path: Path):
        with Image.open(img_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Crop centralizado focando no terço superior (rosto/ombros)
            img_cropped = ImageOps.fit(
                img,
                self.target_size,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.0),
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img_cropped.save(output_path, quality=98)

    def prepare(self, input_dir: Path, output_dir: Path):
        input_dir = input_dir.resolve()
        output_dir = output_dir.resolve()
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Diretório de dataset não encontrado: {input_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)
        valid_extensions = (".png", ".jpg", ".jpeg", ".webp")

        files = sorted(
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in valid_extensions
        )
        print(f"Processando {len(files)} imagens para {self.target_size[0]}x{self.target_size[1]}...")

        for img_input_path in files:
            name = img_input_path.stem
            img_output_path = output_dir / f"{name}.png"

            self.process_image(img_input_path, img_output_path)

            txt_input_path = input_dir / f"{name}.txt"
            txt_output_path = output_dir / txt_input_path.name

            if txt_input_path.is_file():
                shutil.copy2(txt_input_path, txt_output_path)

        print(f"Dataset pronto em: '{output_dir}'")


def main():
    parser = argparse.ArgumentParser(description="Prepara imagens e legendas para treino.")
    parser.add_argument("--input-dir", type=Path, default=Path("dataset/sk_marcy"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/sk_marcy_prepared"))
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()

    preparer = DatasetPreparer(target_size=args.resolution)
    preparer.prepare(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
