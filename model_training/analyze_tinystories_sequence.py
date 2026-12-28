import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR / "dataset" / "processed" / "tinystories_encoded"
)

SPLITS = ["train", "validation", "test"]

BLOCK_SIZES = [128, 256, 512, 1024]


def analyze_file(split):

    file_path = DATA_DIR / f"{split}.jsonl"

    lengths = []
    total_tokens = 0

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            length = record["token_count"]

            lengths.append(length)
            total_tokens += length

    print("\n" + "=" * 60)
    print(f"{split.upper()} SEQUENCE ANALYSIS")
    print("=" * 60)

    if not lengths:
        print("No encoded stories found.")
        print("The split file is empty or missing.")
        print("=" * 60)
        return

    print("Total stories :", len(lengths))
    print("Total tokens  :", total_tokens)
    print("Average length:", round(total_tokens / len(lengths), 2))
    print("Minimum length:", min(lengths))
    print("Maximum length:", max(lengths))

    print("\nBLOCK SIZE COVERAGE")
    print("-" * 60)

    for size in BLOCK_SIZES:

        fitting = sum(1 for length in lengths if length <= size)

        percentage = (fitting / len(lengths)) * 100

        print(
            f"{size:5} tokens : "
            f"{fitting:6}/{len(lengths)} "
            f"stories ({percentage:.2f}%) fit completely"
        )


def main():

    print("=" * 60)
    print("TINY STORIES SEQUENCE LENGTH ANALYSIS")
    print("=" * 60)

    for split in SPLITS:
        analyze_file(split)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
