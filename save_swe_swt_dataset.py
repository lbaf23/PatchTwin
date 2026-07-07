import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from utils.jsonl_utils import write_jsonl


DEFAULT_SWEBENCH_DATASET = "SWE-bench/SWE-bench_Verified"
DEFAULT_SWTBENCH_DATASET = "eth-sri/SWT-bench_Verified_bm25_27k_zsp"
DEFAULT_SPLIT = "test"
DEFAULT_OUTPUT_FILE = Path("data") / "dataset_swe_swt.jsonl"
EXPECTED_OVERLAP_COUNT = 433


def dataset_to_dict_by_id(dataset: Any) -> Dict[str, Dict[str, Any]]:
    return {
        item["instance_id"]: dict(item)
        for item in dataset
        if item.get("instance_id")
    }


def build_output_record(
    swebench_item: Dict[str, Any],
    swtbench_item: Dict[str, Any],
) -> Dict[str, Any]:
    output_item = dict(swebench_item)
    conflict_keys: List[str] = []

    for key, swtbench_value in swtbench_item.items():
        if key not in output_item:
            output_item[key] = swtbench_value
            continue

        if output_item[key] == swtbench_value:
            continue

        conflict_keys.append(key)
        swtbench_key = f"swtbench_{key}"
        output_item[swtbench_key] = swtbench_value

    return output_item


def make_dataset(
    swebench_dataset_name: str,
    swtbench_dataset_name: str,
    split: str,
    output_file: str,
    expected_count: int,
    strict_count: bool,
) -> None:
    print(f"Load SWE-bench dataset: {swebench_dataset_name} ({split})...")
    try:
        swebench_dataset = load_dataset(swebench_dataset_name, split=split)
    except Exception as exc:
        print(f"Failed to load SWE-bench dataset: {exc}")
        sys.exit(1)

    print(f"Load SWT-bench dataset: {swtbench_dataset_name} ({split})...")
    try:
        swtbench_dataset = load_dataset(swtbench_dataset_name, split=split)
    except Exception as exc:
        print(f"Failed to load SWT-bench dataset: {exc}")
        sys.exit(1)

    swebench_by_id = dataset_to_dict_by_id(swebench_dataset)
    swtbench_by_id = dataset_to_dict_by_id(swtbench_dataset)

    overlap_ids = [
        item["instance_id"]
        for item in swebench_dataset
        if item.get("instance_id") in swtbench_by_id
    ]

    print(f"Found {len(overlap_ids)} overlapping instances.")

    if len(overlap_ids) != expected_count:
        message = (
            f"Expected {expected_count} overlapping instances, "
            f"but found {len(overlap_ids)}."
        )
        if strict_count:
            print(message)
            sys.exit(1)
        print(f"Warning: {message}")

    merged_data: List[Dict[str, Any]] = [
        build_output_record(
            swebench_item=swebench_by_id[instance_id],
            swtbench_item=swtbench_by_id[instance_id],
        )
        for instance_id in overlap_ids
    ]

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(str(output_path), merged_data)

    print(f"Saved {len(merged_data)} records to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect the overlapping Verified instances between SWE-bench "
            "and SWT-bench and save them to a jsonl file."
        )
    )
    parser.add_argument(
        "--swebench_dataset_name",
        type=str,
        default=DEFAULT_SWEBENCH_DATASET,
        help="Hugging Face dataset name for SWE-bench Verified.",
    )
    parser.add_argument(
        "--swtbench_dataset_name",
        type=str,
        default=DEFAULT_SWTBENCH_DATASET,
        help="Hugging Face dataset name for SWT-bench Verified.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help="Dataset split to load from both datasets.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=str(DEFAULT_OUTPUT_FILE),
        help="Output jsonl file path.",
    )
    parser.add_argument(
        "--expected_count",
        type=int,
        default=EXPECTED_OVERLAP_COUNT,
        help="Expected overlap size.",
    )
    parser.add_argument(
        "--no_strict_count",
        action="store_true",
        help="Do not exit when the overlap size differs from expected_count.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_dataset(
        swebench_dataset_name=args.swebench_dataset_name,
        swtbench_dataset_name=args.swtbench_dataset_name,
        split=args.split,
        output_file=args.output_file,
        expected_count=args.expected_count,
        strict_count=not args.no_strict_count,
    )
