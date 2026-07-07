import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_SWT_DATASET = "data/dataset_swe_swt.jsonl"
BENCHMARK_PATCH_FIELDS = {
    "swe": "code_patch",
    "swt": "test_patch",
}
BENCHMARK_OUTPUT_NAMES = {
    "swe": "preds_run_{run_id}.json",
    "swt": "test_preds_run_{run_id}.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate official SWE-bench and SWT-Bench prediction files."
    )
    parser.add_argument("--run_name", required=True, help="Run name used in results_<run_name>.")
    parser.add_argument("--run_id", type=int, default=0, help="Run id directory to read.")
    parser.add_argument(
        "--benchmark",
        choices=("swt", "swe", "both"),
        default="swt",
        help="Prediction format to generate. Defaults to swt for backward compatibility.",
    )
    parser.add_argument(
        "--results_root",
        default="",
        help="Optional explicit results root. Defaults to results_<run_name>.",
    )
    parser.add_argument(
        "--output",
        default="",
        help=(
            "Output path when generating one benchmark. Defaults to the benchmark-specific "
            "file under <results_root>. Cannot be used with --benchmark both."
        ),
    )
    parser.add_argument(
        "--model_name",
        default="",
        help="Optional override for model_name_or_path. Defaults to result.json model_name.",
    )
    parser.add_argument(
        "--patch_field",
        default="",
        help="Optional patch field override. Defaults to code_patch for SWE and test_patch for SWT.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_SWT_DATASET,
        help=(
            "SWT dataset JSONL used to select and order SWT instances. "
            f"Defaults to {DEFAULT_SWT_DATASET}."
        ),
    )
    empty_group = parser.add_mutually_exclusive_group()
    empty_group.add_argument(
        "--include_empty",
        dest="exclude_empty",
        action="store_false",
        help="Include entries whose exported patch is empty (the default).",
    )
    empty_group.add_argument(
        "--exclude_empty",
        dest="exclude_empty",
        action="store_true",
        help="Exclude entries whose exported patch is empty (they are included by default).",
    )
    parser.set_defaults(exclude_empty=False)
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_result_files(results_root: Path, run_id: int) -> List[Path]:
    files = list(results_root.glob(f"*/{run_id}/result.json"))
    files.sort(key=lambda path: path.parent.parent.name)
    return files


def read_dataset_instance_ids(path: Path) -> List[str]:
    instance_ids: List[str] = []
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            instance_id = item.get("instance_id", "")
            if not instance_id:
                raise ValueError(f"Missing instance_id in {path}:{line_number}")
            if instance_id in seen:
                raise ValueError(f"Duplicate instance_id in {path}: {instance_id}")
            seen.add(instance_id)
            instance_ids.append(instance_id)
    return instance_ids


def build_pred_entry(
    result: Dict[str, Any],
    model_name_override: str,
    patch_field: str,
) -> Optional[Dict[str, str]]:
    instance_id = result.get("instance_id", "")
    if not instance_id:
        return None

    model_name = model_name_override or result.get("model_name", "") or "unknown"
    model_patch = result.get(patch_field, "") or ""

    return {
        "instance_id": instance_id,
        "model_name_or_path": model_name,
        "model_patch": model_patch,
    }


def write_predictions(output_path: Path, preds: List[Dict[str, str]]) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    if args.benchmark == "both" and args.output:
        raise ValueError("--output cannot be used with --benchmark both.")

    results_root = Path(args.results_root or f"results_{args.run_name}")
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")

    result_files = find_result_files(results_root, args.run_id)
    results_by_id: Dict[str, Dict[str, Any]] = {}
    skipped_invalid = 0
    for result_file in result_files:
        result = read_json(result_file)
        instance_id = result.get("instance_id", "")
        if not instance_id:
            skipped_invalid += 1
            continue
        if instance_id in results_by_id:
            raise ValueError(f"Duplicate result for instance_id: {instance_id}")
        results_by_id[instance_id] = result

    benchmarks = ("swt", "swe") if args.benchmark == "both" else (args.benchmark,)
    dataset_path: Optional[Path] = None
    dataset_instance_ids: List[str] = []
    if "swt" in benchmarks:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            raise FileNotFoundError(f"SWT dataset not found: {dataset_path}")
        dataset_instance_ids = read_dataset_instance_ids(dataset_path)

        missing_instance_ids = [
            instance_id
            for instance_id in dataset_instance_ids
            if instance_id not in results_by_id
        ]
        if missing_instance_ids:
            sample = ", ".join(missing_instance_ids[:10])
            raise ValueError(
                f"Missing results for {len(missing_instance_ids)} SWT instances: {sample}"
            )

    reports: Dict[str, Dict[str, Any]] = {}
    for benchmark in benchmarks:
        patch_field = args.patch_field or BENCHMARK_PATCH_FIELDS[benchmark]
        instance_ids = dataset_instance_ids if benchmark == "swt" else sorted(results_by_id)
        preds: List[Dict[str, str]] = []
        skipped_empty = 0

        for instance_id in instance_ids:
            entry = build_pred_entry(results_by_id[instance_id], args.model_name, patch_field)
            # Results are indexed only after validating their instance_id above.
            assert entry is not None
            if args.exclude_empty and not entry["model_patch"].strip():
                skipped_empty += 1
                continue
            preds.append(entry)

        default_name = BENCHMARK_OUTPUT_NAMES[benchmark].format(run_id=args.run_id)
        output_path = Path(args.output) if args.output else results_root / default_name
        write_predictions(output_path, preds)
        reports[benchmark] = {
            "patch_field": patch_field,
            "instance_count": len(instance_ids),
            "pred_count": len(preds),
            "skipped_empty_count": skipped_empty,
            "output_path": str(output_path),
        }

    print(
        json.dumps(
            {
                "results_root": str(results_root),
                "run_id": args.run_id,
                "benchmark": args.benchmark,
                "dataset": str(dataset_path) if dataset_path else None,
                "result_file_count": len(result_files),
                "skipped_invalid_count": skipped_invalid,
                "reports": reports,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
