import argparse
from pathlib import Path

from dataset_preparer import DatasetPreparer


def main():
    parser = argparse.ArgumentParser(
        description="Recorta uma imagem para o formato do dataset.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()

    DatasetPreparer(args.resolution).process_image(args.input, args.output)


if __name__ == "__main__":
    main()
