import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import generator
from benchmark import discover_loras
from config import GenerationConfig, PromptConfig, load_prompts
from dataset_preparer import DatasetPreparer


class GeneratorCliTests(unittest.TestCase):
    def test_main_uses_defaults_when_arguments_are_omitted(self):
        prompts = (PromptConfig("test prompt", "test caption"),)
        with (
            patch("sys.argv", ["generator.py"]),
            patch("generator.load_prompts", return_value=prompts) as load_prompts,
            patch("generator.generate_character") as generate_character,
        ):
            generator.main()

        load_prompts.assert_called_once_with(
            Path("prompts/sk_marcy/prompts.csv")
        )
        config = generate_character.call_args.args[0]
        self.assertEqual(config.model_id, GenerationConfig().model_id)
        self.assertEqual(config.name, "character")
        self.assertEqual(config.output_path, "output/character")
        generate_character.assert_called_once_with(
            config,
            num_images=20,
            is_test=False,
        )

    def test_main_passes_explicit_arguments(self):
        prompts = (PromptConfig("test prompt", "test caption"),)
        args = [
            "generator.py",
            "--character-name",
            "test-character",
            "--model-id",
            "example-org/test-model",
            "--prompts-csv",
            "custom-prompts.csv",
            "--num-images",
            "3",
            "--output-dir",
            "custom-output",
            "--is_test",
        ]
        with (
            patch("sys.argv", args),
            patch("generator.load_prompts", return_value=prompts) as load_prompts,
            patch("generator.generate_character") as generate_character,
        ):
            generator.main()

        load_prompts.assert_called_once_with(Path("custom-prompts.csv"))
        config = generate_character.call_args.args[0]
        self.assertEqual(config.model_id, "example-org/test-model")
        self.assertEqual(GenerationConfig().model_id, "RunDiffusion/Juggernaut-XL-v9")
        self.assertEqual(config.name, "test-character")
        self.assertEqual(config.output_path, "custom-output")
        generate_character.assert_called_once_with(
            config,
            num_images=3,
            is_test=True,
        )

    def test_is_test_loads_and_validates_pipeline_without_inference(self):
        prompts = (
            PromptConfig("first prompt", "first caption"),
            PromptConfig("second prompt", "second caption"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "output"
            config = GenerationConfig(
                prompt_configs=prompts,
                output_path=str(output_path),
            )
            pipeline = Mock()
            with (
                patch("generator.get_mps_device", return_value="mock-device"),
                patch(
                    "generator.build_sdxl_pipeline",
                    return_value=pipeline,
                ) as build_pipeline,
                patch("generator.validate_prompt_limit") as validate_prompt,
                patch("generator.clear_vram"),
            ):
                generator.generate_character(config, num_images=2, is_test=True)

            build_pipeline.assert_called_once_with(config, "mock-device")
            self.assertEqual(validate_prompt.call_count, 3)
            pipeline.assert_not_called()
            self.assertEqual(list(output_path.iterdir()), [])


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
