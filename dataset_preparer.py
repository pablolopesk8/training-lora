import os
import shutil
from PIL import Image, ImageOps

class DatasetPreparer:
    """
    Padroniza e ajusta o dataset de imagens para 1024x1024 (padrão SDXL),
    preservando os arquivos de legenda .txt sincronizados.
    """
    def __init__(self, target_size: int = 1024):
        self.target_size = (target_size, target_size)

    def process_image(self, img_path: str, output_path: str):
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
            img_cropped.save(output_path, quality=98)

    def prepare(self, input_dir: str, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        valid_extensions = ('.png', '.jpg', '.jpeg', '.webp')
        
        files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]
        print(f"Processando {len(files)} imagens para {self.target_size[0]}x{self.target_size[1]}...")

        for filename in files:
            name, _ = os.path.splitext(filename)
            img_input_path = os.path.join(input_dir, filename)
            img_output_path = os.path.join(output_dir, f"{name}.png")

            self.process_image(img_input_path, img_output_path)

            txt_filename = f"{name}.txt"
            txt_input_path = os.path.join(input_dir, txt_filename)
            txt_output_path = os.path.join(output_dir, txt_filename)

            if os.path.exists(txt_input_path):
                shutil.copy2(txt_input_path, txt_output_path)

        print(f"Dataset pronto em: '{output_dir}'")

if __name__ == "__main__":
    TARGET_RESOLUTION = 1024
    
    preparer = DatasetPreparer(target_size=TARGET_RESOLUTION)
    preparer.prepare(
        input_dir="./dataset/sk_marcy", 
        output_dir="./dataset/sk_marcy_prepared"
    )
