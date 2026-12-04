import tempfile
import unittest
from pathlib import Path

from PIL import Image

from benchmark import discover_loras
from config import GenerationConfig, load_prompts
from dataset_preparer import DatasetPreparer


class PromptInfrastructureTests(unittest.TestCase):
    def test_load_prompts_requires_prompt_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "prompts.csv"
            csv_path.write_text("caption_txt\nhello\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_prompts(csv_path)

    def test_load_prompts_keeps_character_specific_data_out_of_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "prompts.csv"
            csv_path.write_text(
                "prompt,caption_txt\nportrait of test character,test caption\n",
                encoding="utf-8",
            )

            prompts = load_prompts(csv_path)

        self.assertEqual(len(prompts), 1)
        self.assertEqual(prompts[0].text, "portrait of test character")
        self.assertEqual(GenerationConfig().name, "character")


class LoraInfrastructureTests(unittest.TestCase):
    def test_discover_loras_uses_safetensors_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lora_dir = Path(temp_dir)
            (lora_dir / "epoch_8.safetensors").touch()
            (lora_dir / "epoch_9.safetensors").touch()

            discovered = discover_loras(lora_dir)

        self.assertEqual(sorted(discovered), ["epoch_8", "epoch_9"])

    def test_discover_loras_rejects_empty_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                discover_loras(Path(temp_dir))


class DatasetInfrastructureTests(unittest.TestCase):
    def test_prepare_copies_caption_and_normalizes_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_dir = temp_path / "input"
            output_dir = temp_path / "output"
            input_dir.mkdir()

            Image.new("RGB", (800, 600), "red").save(input_dir / "1.jpg")
            (input_dir / "1.txt").write_text("test character", encoding="utf-8")

            DatasetPreparer(target_size=512).prepare(input_dir, output_dir)

            with Image.open(output_dir / "1.png") as prepared:
                self.assertEqual(prepared.size, (512, 512))
            self.assertEqual(
                (output_dir / "1.txt").read_text(encoding="utf-8"),
                "test character",
            )


if __name__ == "__main__":
    unittest.main()
