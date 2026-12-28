import json
import math
from pathlib import Path

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "tinystories_encoded"
)

OUTPUT_DIR = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "tinystories_lm"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

BLOCK_SIZE = 512

PAD_ID = 0

SPLITS = ["train", "validation", "test"]


# --------------------------------------------------
# 3. LOAD TOKEN IDS
# --------------------------------------------------

def load_tokens(file_path):

    all_tokens = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            all_tokens.extend(record["input_ids"])

    return all_tokens


# --------------------------------------------------
# 4. PREPARE NEXT-TOKEN PREDICTION BLOCKS
# --------------------------------------------------

def prepare_split(split_name):

    print(f"\nPreparing {split_name} dataset...")

    input_file = INPUT_DIR / f"{split_name}.jsonl"

    output_file = OUTPUT_DIR / f"{split_name}_lm.jsonl"

    if not input_file.exists():
        print(f"\nSkipping {split_name}: input file not found: {input_file}")
        return

    tokens = load_tokens(input_file)

    total_tokens = len(tokens)

    # Each target predicts the next token.
    # The final source token has no next-token target.
    usable_targets = total_tokens - 1

    total_blocks = math.ceil(
        usable_targets / BLOCK_SIZE
    )

    valid_targets = 0

    with open(output_file, "w", encoding="utf-8") as output:

        for block_index in range(total_blocks):

            start = block_index * BLOCK_SIZE

            end = min(
                start + BLOCK_SIZE,
                usable_targets
            )

            # Input sequence
            x = tokens[start:end]

            # Target sequence shifted by one position
            y = tokens[start + 1:end + 1]

            actual_length = len(x)

            # Pad the final incomplete block
            padding = BLOCK_SIZE - actual_length

            if padding > 0:

                x.extend([PAD_ID] * padding)

                y.extend([-100] * padding)

            valid_targets += actual_length

            output_record = {
                "input_ids": x,
                "target_ids": y,
                "valid_targets": actual_length
            }

            output.write(
                json.dumps(output_record) + "\n"
            )

    print("Original tokens :", total_tokens)
    print("Training blocks :", total_blocks)
    print("Block size      :", BLOCK_SIZE)
    print("Valid targets   :", valid_targets)
    print("Output file     :", output_file)


# --------------------------------------------------
# 5. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TINY STORIES LANGUAGE MODEL DATA PREPARATION")
    print("=" * 60)

    for split in SPLITS:

        prepare_split(split)

    print("\n" + "=" * 60)
    print("LM DATA PREPARATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()