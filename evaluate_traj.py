import argparse
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm

from utils.docker_container import DockerContainer
from utils.file_utils import create_dirs, read_json
from utils.jsonl_utils import read_jsonl

from swebench.harness.constants import (
    FAIL_ONLY_REPOS,
    FAIL_TO_PASS,
    KEY_INSTANCE_ID,
    PASS_TO_PASS,
    EvalType,
    ResolvedStatus,
)
from swebench.harness.grading import get_eval_tests_report, get_resolution_status
from swebench.harness.log_parsers import MAP_REPO_TO_PARSER


DEFAULT_DATASET_PATH = "data/dataset.jsonl"
REQUIRED_DATASET_FIELDS = [
    "instance_id",
    "repo",
    "base_commit",
    "patch",
    "test_patch",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trajectory run_test actions.")
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help="Path to a saved dataset file (.jsonl/.json).",
    )
    parser.add_argument("--run_name", required=True)
    parser.add_argument(
        "--max_workers",
        type=int,
        default=1,
        help="Maximum number of instances to evaluate in parallel.",
    )
    parser.add_argument(
        "--run_id",
        type=int,
        default=0,
        help="Only evaluate a specific run id.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Start index in the dataset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for number of dataset items to evaluate. 0 means all.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing *_eval.json files.",
    )
    return parser.parse_args()


def resolve_path(input_path: str, default_dir: str) -> str:
    path = Path(input_path)
    if path.exists():
        return str(path)

    candidate = Path(default_dir) / input_path
    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError(f"Path not found: {input_path}")


def normalize_dataset(data: Any, dataset_path: str) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        for key in ("data", "dataset", "items", "instances"):
            candidate = data.get(key)
            if isinstance(candidate, list):
                data = candidate
                break

    if not isinstance(data, list):
        raise ValueError(f"Dataset must be a list of records: {dataset_path}")

    normalized: List[Dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item at index {index} is not an object: {dataset_path}")

        missing_fields = [field for field in REQUIRED_DATASET_FIELDS if field not in item]
        if missing_fields:
            raise ValueError(
                f"Dataset item at index {index} is missing required fields {missing_fields}: {dataset_path}"
            )

        normalized.append(item)

    return normalized


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    if dataset_path.endswith(".jsonl"):
        return normalize_dataset(read_jsonl(dataset_path), dataset_path)
    if dataset_path.endswith(".json"):
        return normalize_dataset(read_json(dataset_path), dataset_path)
    raise ValueError(f"Unsupported dataset file type: {dataset_path}")


def build_logger(log_file: str, logger_name: str) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def parse_test_list(raw_value: Any) -> List[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        return [str(x) for x in raw_value]
    if isinstance(raw_value, str):
        raw_value = raw_value.strip()
        if raw_value == "":
            return []
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            return [raw_value]
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    raise ValueError(f"Unsupported test list format: {type(raw_value)}")


def grade_code_eval_with_swebench(
        dataset_item: Dict[str, Any],
        stdout: str,
        stderr: str,
) -> Dict[str, Any]:
    """
    Grade code patch using SWE-bench's official log parser + grading logic.

    FAIL_TO_PASS failure = issue tests still failing.
    PASS_TO_PASS failure = regression tests failing.
    """
    repo = dataset_item["repo"]
    if repo not in MAP_REPO_TO_PARSER:
        raise ValueError(f"No SWE-bench log parser found for repo: {repo}")

    fail_to_pass = parse_test_list(dataset_item.get(FAIL_TO_PASS))
    pass_to_pass = parse_test_list(dataset_item.get(PASS_TO_PASS))

    log = f"{stdout}\n{stderr}"
    test_spec = SimpleNamespace(
        instance_id=dataset_item["instance_id"],
        repo=repo,
        version=str(dataset_item.get("version", "")),
        FAIL_TO_PASS=fail_to_pass,
        PASS_TO_PASS=pass_to_pass,
    )

    status_map = MAP_REPO_TO_PARSER[repo](log, test_spec)

    eval_ref = {
        KEY_INSTANCE_ID: dataset_item["instance_id"],
        FAIL_TO_PASS: fail_to_pass,
        PASS_TO_PASS: pass_to_pass,
    }

    eval_type = (
        EvalType.FAIL_ONLY
        if repo in FAIL_ONLY_REPOS
        else EvalType.PASS_AND_FAIL
    )

    tests_status = get_eval_tests_report(
        eval_status_map=status_map,
        gold_results=eval_ref,
        eval_type=eval_type,
    )
    resolved_status = get_resolution_status(tests_status)
    resolved = resolved_status == ResolvedStatus.FULL.value

    fail_to_pass_success = tests_status[FAIL_TO_PASS]["success"]
    fail_to_pass_failure = tests_status[FAIL_TO_PASS]["failure"]
    pass_to_pass_success = tests_status[PASS_TO_PASS]["success"]
    pass_to_pass_failure = tests_status[PASS_TO_PASS]["failure"]

    fail_to_pass_tests_resolved = len(fail_to_pass_failure) == 0
    pass_to_pass_tests_resolved = len(pass_to_pass_failure) == 0

    return {
        "resolved": resolved,
        "resolved_status": resolved_status,

        "fail_to_pass_tests_resolved": fail_to_pass_tests_resolved,
        "pass_to_pass_tests_resolved": pass_to_pass_tests_resolved,

        "fail_to_pass": {
            "success": fail_to_pass_success,
            "failure": fail_to_pass_failure,
            "success_count": len(fail_to_pass_success),
            "failure_count": len(fail_to_pass_failure),
            "total_count": len(fail_to_pass),
        },
        "pass_to_pass": {
            "success": pass_to_pass_success,
            "failure": pass_to_pass_failure,
            "success_count": len(pass_to_pass_success),
            "failure_count": len(pass_to_pass_failure),
            "total_count": len(pass_to_pass),
        },
    }


def find_run_dirs(instance_dir: str, selected_run_id: int) -> List[Tuple[int, str]]:
    if not os.path.isdir(instance_dir):
        return []

    run_dirs = []
    for entry in os.listdir(instance_dir):
        entry_path = os.path.join(instance_dir, entry)
        if not os.path.isdir(entry_path):
            continue
        if not entry.isdigit():
            continue
        run_id = int(entry)
        if selected_run_id >= 0 and run_id != selected_run_id:
            continue
        run_dirs.append((run_id, entry_path))

    run_dirs.sort(key=lambda x: x[0])
    return run_dirs


def find_action_files(actions_dir: str) -> List[str]:
    if not os.path.isdir(actions_dir):
        return []

    action_files = []
    for entry in os.listdir(actions_dir):
        if re.fullmatch(r"\[\d+\]-\d+-run_test\.json", entry) is None:
            continue
        action_files.append(os.path.join(actions_dir, entry))

    def sort_key(file_path: str) -> Tuple[int, int, str]:
        name = os.path.basename(file_path)
        match = re.fullmatch(r"\[(\d+)\]-(\d+)-run_test\.json", name)
        if match is not None:
            return int(match.group(1)), int(match.group(2)), name
        return 10 ** 9, 10 ** 9, name

    action_files.sort(key=sort_key)
    return action_files


def action_succeeded(action_path: str) -> bool:
    return bool(read_json(action_path).get("succeed"))


def tuple_result_to_dict(container: DockerContainer, result: Optional[Tuple[int, str, str]]) -> Optional[Dict[str, Any]]:
    if result is None:
        return None

    ret_code, stdout, stderr = result
    return {
        "ret_code": ret_code,
        "stdout": stdout,
        "stderr": stderr,
    }


def evaluate_patch_pair(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        code_patch: str,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "code_patch_non_empty": bool(code_patch.strip()),
    }

    # Evaluate code patch
    code_eval_report = {}
    if code_patch.strip() != "":
        res = container.eval_patches(
            test_patch=dataset_item["test_patch"],
            code_patch=code_patch,
            mode="official"
        )
        if res["succeed"]:
            code_eval_report = grade_code_eval_with_swebench(
                dataset_item=dataset_item,
                stdout=res["stdout"],
                stderr=res["stderr"],
            )

    result["code_eval"] = {
        "resolved": code_eval_report.get("resolved", False),
        "resolved_status": code_eval_report.get("resolved_status", ""),
        "fail_to_pass_tests_resolved": code_eval_report.get("fail_to_pass_tests_resolved", False),
        "pass_to_pass_tests_resolved": code_eval_report.get("pass_to_pass_tests_resolved", False),
        "fail_to_pass": code_eval_report.get("fail_to_pass", {}),
        "pass_to_pass": code_eval_report.get("pass_to_pass", {}),
    }
    return result


def evaluate_action(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        action_path: str,
) -> Dict[str, Any]:
    action = read_json(action_path)
    result = evaluate_patch_pair(
        container=container,
        dataset_item=dataset_item,
        code_patch=action.get("code_patch", ""),
    )
    result.update(
        {
            "action_file": action_path,
            "step": action.get("step"),
            "action": action.get("action"),
        }
    )
    return result


def evaluate_final_result(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        result_path: str,
) -> Dict[str, Any]:
    final_result = read_json(result_path)
    evaluation = evaluate_patch_pair(
        container=container,
        dataset_item=dataset_item,
        code_patch=final_result.get("final_code_patch", final_result.get("code_patch", "")) or "",
    )
    evaluation.update(
        {
            "result_file": result_path,
            "status": final_result.get("status"),
            "finished": final_result.get("finished"),
            "finish_reason": final_result.get("finish_reason"),
            "task_finished": final_result.get("task_finished"),
        }
    )
    return evaluation


def write_json(file_path: str, content: Dict[str, Any]) -> None:
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, indent=2)


def _update_final_summary(summary: Dict[str, Any], final_eval_result: Dict[str, Any]) -> None:
    code_resolved = bool(final_eval_result.get("code_eval", {}).get("resolved"))
    if code_resolved:
        summary["final_code_resolved_count"] += 1
    else:
        summary["final_code_unresolved_count"] += 1


def process_instance(
        index: int,
        run_name: str,
        dataset_item: Dict[str, Any],
        results_root: str,
        logs_root: str,
        selected_run_id: int,
        overwrite: bool,
) -> Dict[str, Any]:
    instance_id = dataset_item["instance_id"]
    instance_dir = os.path.join(results_root, instance_id)
    create_dirs(instance_dir)
    log_instance_dir = os.path.join(logs_root, instance_id)
    create_dirs(log_instance_dir)

    log_path = os.path.join(log_instance_dir, "evaluate_traj.log")
    logger = build_logger(
        log_file=log_path,
        logger_name=f"evaluate_traj.{threading.get_ident()}.{index}.{instance_id}",
    )

    summary: Dict[str, Any] = {
        "index": index,
        "instance_id": instance_id,
        "repo": dataset_item["repo"],
        "run_count": 0,
        "final_result_count": 0,
        "final_skipped_existing_count": 0,
        "final_code_resolved_count": 0,
        "final_code_unresolved_count": 0,
        "status": "success",
        "error": "",
    }

    run_dirs = find_run_dirs(instance_dir, selected_run_id)
    summary["run_count"] = len(run_dirs)
    if len(run_dirs) == 0:
        return summary

    pending_actions: List[Tuple[int, str, str]] = []
    pending_finals: List[Tuple[int, str, str]] = []

    container = None
    try:
        for run_id, run_dir in run_dirs:
            actions_dir = os.path.join(run_dir, "actions")
            action_files = find_action_files(actions_dir)

            for action_path in action_files:
                if not action_succeeded(action_path):
                    continue
                eval_path = action_path[:-5] + "_eval.json"
                if os.path.exists(eval_path) and not overwrite:
                    continue
                pending_actions.append((run_id, action_path, eval_path))

            result_path = os.path.join(run_dir, "result.json")
            if os.path.exists(result_path):
                summary["final_result_count"] += 1
                result_eval_path = os.path.join(run_dir, "result_eval.json")
                if os.path.exists(result_eval_path) and not overwrite:
                    summary["final_skipped_existing_count"] += 1
                    _update_final_summary(summary, read_json(result_eval_path))
                else:
                    pending_finals.append((run_id, result_path, result_eval_path))

        if not pending_actions and not pending_finals:
            return summary

        container = DockerContainer(
            instance_id=instance_id,
            repo_name=dataset_item["repo"],
            run_name=f"evaluate_traj_{run_name}_{instance_id}_{selected_run_id}",
            commit=dataset_item["base_commit"],
            logger=logger,
        )

        for run_id, action_path, eval_path in pending_actions:
            eval_result = evaluate_action(container, dataset_item, action_path)
            eval_result["instance_id"] = instance_id
            eval_result["run_id"] = run_id
            write_json(eval_path, eval_result)

        for run_id, result_path, result_eval_path in pending_finals:
            final_eval_result = evaluate_final_result(container, dataset_item, result_path)
            final_eval_result["instance_id"] = instance_id
            final_eval_result["run_id"] = run_id
            write_json(result_eval_path, final_eval_result)
            _update_final_summary(summary, final_eval_result)

    except Exception as exc:
        logger.exception("Failed to evaluate instance")
        summary["status"] = "error"
        summary["error"] = str(exc)
    finally:
        if container is not None:
            container.close()

    return summary


class ProgressBar:
    def __init__(self, total: int) -> None:
        self.total = total
        self.current = 0
        self.lock = threading.Lock()
        self._tqdm = tqdm(total=total, desc="Evaluate", unit="instance")

    def update(self, step: int = 1) -> None:
        with self.lock:
            self.current += step
            self._tqdm.update(step)
            if self.current >= self.total:
                self._tqdm.close()


def main() -> None:
    args = parse_args()
    if args.max_workers <= 0:
        raise ValueError("--max_workers must be greater than 0.")
    if args.offset < 0:
        raise ValueError("--offset must be greater than or equal to 0.")
    if args.limit < 0:
        raise ValueError("--limit must be greater than or equal to 0.")

    dataset_path = args.dataset
    dataset = load_dataset(dataset_path)
    if args.offset:
        dataset = dataset[args.offset:]
    if args.limit:
        dataset = dataset[:args.limit]

    results_root = f"results_{args.run_name}"
    logs_root = f"logs_{results_root}"
    create_dirs(results_root)
    create_dirs(logs_root)

    progress = ProgressBar(total=len(dataset))
    summaries: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_map = {
            executor.submit(
                process_instance,
                args.offset + index,
                args.run_name,
                item,
                results_root,
                logs_root,
                args.run_id,
                args.overwrite,
            ): item["instance_id"]
            for index, item in enumerate(dataset)
        }

        for future in as_completed(future_map):
            summaries.append(future.result())
            progress.update()

    summaries.sort(key=lambda item: item["index"])
    report = {
        "dataset_path": dataset_path,
        "results_root": results_root,
        "logs_root": logs_root,
        "selected_run_id": args.run_id,
        "max_workers": args.max_workers,
        "total_instances": len(dataset),
        "instances": summaries,
        "success_count": sum(1 for item in summaries if item["status"] == "success"),
        "error_count": sum(1 for item in summaries if item["status"] == "error"),
        "run_count": sum(item["run_count"] for item in summaries),
        "final_result_count": sum(item["final_result_count"] for item in summaries),
        "final_skipped_existing_count": sum(item["final_skipped_existing_count"] for item in summaries),
        "final_code_resolved_count": sum(item["final_code_resolved_count"] for item in summaries),
        "final_code_unresolved_count": sum(item["final_code_unresolved_count"] for item in summaries),
    }

    summary_path = os.path.join(results_root, "evaluate_traj_summary.json")
    write_json(summary_path, report)
    print(json.dumps(
        {
            "summary_path": summary_path,
            "total_instances": report["total_instances"],
            "run_count": report["run_count"],
            "final_result_count": report["final_result_count"],
            "final_code_resolved_count": report["final_code_resolved_count"],
            "final_code_unresolved_count": report["final_code_unresolved_count"],
            "error_count": report["error_count"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
