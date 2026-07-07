import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from utils.jsonl_utils import write_jsonl


DEFAULT_DATASET_NAME = "SWE-bench/SWE-bench_Verified"
DEFAULT_SPLIT = "test"
DEFAULT_OUTPUT_FILE = Path("data") / "dataset.jsonl"


def dataset_to_records(dataset: Any) -> List[Dict[str, Any]]:
    return [dict(item) for item in dataset]


def save_dataset(
    dataset_name: str,
    split: str,
    output_file: str,
) -> None:
    print(f"Load dataset: {dataset_name} ({split})...")
    try:
        dataset = load_dataset(dataset_name, split=split)
    except Exception as exc:
        print(f"Failed to load dataset: {exc}")
        sys.exit(1)

    records = dataset_to_records(dataset)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(str(output_path), records)

    print(f"Saved {len(records)} records to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load the SWE-bench Verified dataset and save it as a jsonl file."
        )
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=DEFAULT_DATASET_NAME,
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help="Dataset split to load.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output jsonl file path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_dataset(
        dataset_name=args.dataset_name,
        split=args.split,
        output_file=args.output_file,
    )
