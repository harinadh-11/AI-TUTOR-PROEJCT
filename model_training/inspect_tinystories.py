import json
from pathlib import Path

# --------------------------------------------------
# 1. Define dataset folder
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset" / "raw" / "tinystories"

FILES = {
    "Training": DATA_DIR / "train.jsonl",
    "Validation": DATA_DIR / "validation.jsonl",
    "Testing": DATA_DIR / "test.jsonl"
}


# --------------------------------------------------
# 2. Function to inspect one JSONL file
# --------------------------------------------------

def inspect_jsonl(file_path, dataset_name):

    print("\n" + "=" * 60)
    print(f"{dataset_name.upper()} DATASET INSPECTION")
    print("=" * 60)

    total_records = 0
    valid_records = 0
    empty_records = 0
    missing_text = 0
    invalid_json = 0

    total_characters = 0
    total_words = 0

    story_lengths = []
    sample_stories = []

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return

    # Read one line at a time to avoid loading the
    # entire dataset into memory.
    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            total_records += 1

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    invalid_json += 1
                    continue

                if "text" not in record:
                    missing_text += 1
                    continue

                text = record["text"]

                if not isinstance(text, str):
                    missing_text += 1
                    continue

                text = text.strip()

                if not text:
                    empty_records += 1
                    continue

                valid_records += 1

                characters = len(text)
                words = len(text.split())

                total_characters += characters
                total_words += words

                story_lengths.append(words)

                # Keep only the first three examples.
                if len(sample_stories) < 3:
                    sample_stories.append(text)

            except json.JSONDecodeError:
                invalid_json += 1

    # --------------------------------------------------
    # 3. Calculate statistics
    # --------------------------------------------------

    average_words = (
        total_words / valid_records
        if valid_records > 0 else 0
    )

    average_characters = (
        total_characters / valid_records
        if valid_records > 0 else 0
    )

    print(f"File name              : {file_path.name}")
    print(f"Total records          : {total_records}")
    print(f"Valid stories          : {valid_records}")
    print(f"Empty stories          : {empty_records}")
    print(f"Missing/invalid text   : {missing_text}")
    print(f"Invalid JSON lines     : {invalid_json}")
    print(f"Total words            : {total_words}")
    print(f"Average words/story    : {average_words:.2f}")
    print(f"Average characters     : {average_characters:.2f}")

    if story_lengths:
        print(f"Shortest story (words) : {min(story_lengths)}")
        print(f"Longest story (words)  : {max(story_lengths)}")

    # --------------------------------------------------
    # 4. Display sample stories
    # --------------------------------------------------

    print("\nSAMPLE STORIES")
    print("-" * 60)

    for index, story in enumerate(sample_stories, start=1):
        print(f"\nStory {index}:")
        print(story[:500])

        if len(story) > 500:
            print("... [remaining text omitted]")


# --------------------------------------------------
# 5. Inspect all three JSONL files
# --------------------------------------------------

def main():

    print("\nTINY STORIES DATASET INSPECTION")
    print("Dataset folder:", DATA_DIR)

    for dataset_name, file_path in FILES.items():
        inspect_jsonl(file_path, dataset_name)

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
