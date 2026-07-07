import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


TOKEN_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens")


@dataclass
class Metrics:
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    def add(self, other: "Metrics") -> None:
        self.llm_calls += other.llm_calls
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.completion_tokens += other.completion_tokens

    def as_average_dict(self, divisor: int) -> Dict[str, float]:
        if divisor == 0:
            return {
                "avg_llm_calls": 0.0,
                "avg_prompt_tokens": 0.0,
                "avg_cached_tokens": 0.0,
                "avg_completion_tokens": 0.0,
            }
        return {
            "avg_llm_calls": self.llm_calls / divisor,
            "avg_prompt_tokens": self.prompt_tokens / divisor,
            "avg_cached_tokens": self.cached_tokens / divisor,
            "avg_completion_tokens": self.completion_tokens / divisor,
        }


def parse_names(raw_names: Iterable[str]) -> List[str]:
    names: List[str] = []
    for raw in raw_names:
        for part in raw.split(","):
            name = part.strip()
            if name and name not in names:
                names.append(name)
    return names


def find_instance_dirs(results_dir: Path, names: List[str]) -> List[Path]:
    instance_dirs = set()
    for name in names:
        pattern = f"*/ */{name}.jsonl".replace(" ", "")
        for file_path in results_dir.glob(pattern):
            instance_dirs.add(file_path.parent)
    return sorted(instance_dirs)


def extract_usage(record: dict) -> Optional[dict]:
    usage = record.get("usage")
    if isinstance(usage, dict):
        return usage
    message = record.get("message")
    if isinstance(message, dict):
        nested_usage = message.get("usage")
        if isinstance(nested_usage, dict):
            return nested_usage
    return None


def parse_jsonl_metrics(file_path: Path) -> Metrics:
    llm_calls = 0
    token_totals = {key: 0 for key in TOKEN_KEYS}

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {file_path} line {line_no}: {exc}") from exc

            if record.get("role") == "assistant":
                llm_calls += 1

            usage = extract_usage(record)
            if not usage:
                continue

            token_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            token_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)

            prompt_details = usage.get("prompt_tokens_details")
            if isinstance(prompt_details, dict):
                token_totals["cached_tokens"] += int(prompt_details.get("cached_tokens") or 0)

    return Metrics(
        llm_calls=llm_calls,
        prompt_tokens=token_totals["prompt_tokens"],
        cached_tokens=token_totals["cached_tokens"],
        completion_tokens=token_totals["completion_tokens"],
    )


def format_avg(value: float) -> str:
    return f"{value:.2f}"


def print_section(title: str, totals: Metrics, instances: int, missing: int) -> None:
    avg = totals.as_average_dict(instances)
    print(f"[{title}]")
    print(f"instances={instances}")
    print(f"missing={missing}")
    print(f"avg_llm_calls={format_avg(avg['avg_llm_calls'])}")
    print(f"avg_prompt_tokens={format_avg(avg['avg_prompt_tokens'])}")
    print(f"avg_cached_tokens={format_avg(avg['avg_cached_tokens'])}")
    print(f"avg_completion_tokens={format_avg(avg['avg_completion_tokens'])}")
    print()


def print_results_summary(results_dir: Path, names: List[str]) -> None:
    if not results_dir.is_dir():
        raise SystemExit(f"Results directory not found: {results_dir}")

    if not names:
        raise SystemExit("No valid names were provided.")

    instance_dirs = find_instance_dirs(results_dir, names)
    if not instance_dirs:
        raise SystemExit(
            f"No matching JSONL files found under {results_dir} for names: {', '.join(names)}"
        )

    per_name_totals: Dict[str, Metrics] = {name: Metrics() for name in names}
    per_name_counts: Dict[str, int] = {name: 0 for name in names}
    per_name_missing: Dict[str, int] = {name: 0 for name in names}

    total_metrics = Metrics()
    total_instances = 0
    total_missing_instances = 0

    for instance_dir in instance_dirs:
        instance_sum = Metrics()
        present_count = 0

        for name in names:
            file_path = instance_dir / f"{name}.jsonl"
            if not file_path.exists():
                per_name_missing[name] += 1
                continue

            metrics = parse_jsonl_metrics(file_path)
            per_name_totals[name].add(metrics)
            per_name_counts[name] += 1
            instance_sum.add(metrics)
            present_count += 1

        if present_count == 0:
            total_missing_instances += 1
            continue

        total_metrics.add(instance_sum)
        total_instances += 1

    print(f"results_dir={results_dir}")
    print(f"names={','.join(names)}")
    print(f"discovered_instance_dirs={len(instance_dirs)}")
    print()

    for name in names:
        print_section(
            title=name,
            totals=per_name_totals[name],
            instances=per_name_counts[name],
            missing=per_name_missing[name],
        )

    if len(names) > 1:
        print_section(
            title="TOTAL",
            totals=total_metrics,
            instances=total_instances,
            missing=total_missing_instances,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Count average LLM calls and token usage for result JSONL files under a results directory."
        )
    )
    parser.add_argument("results_dir", help="Result directory, e.g. results_qwen3.6-35b-a3b-100__guard")
    parser.add_argument(
        "--names",
        nargs="+",
        default=["RepoAgent", "Guard"],
        help="Agent names, e.g. RepoAgent,Guard",
    )
    args = parser.parse_args()

    print_results_summary(Path(args.results_dir), parse_names(args.names))


if __name__ == "__main__":
    main()
