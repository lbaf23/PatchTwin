import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from evaluate_traj import (
    DEFAULT_DATASET_PATH,
    action_succeeded,
    build_logger,
    find_action_files,
    find_run_dirs,
    load_dataset,
    write_json,
)
from utils.docker_container import DockerContainer, extract_test_files
from utils.file_utils import create_dirs, read_json


FAIL_RET_CODES = {1}
PASS_RET_CODE = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate whether trajectory test patches reproduce issues.")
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
        help="Only evaluate a specific run id. Use -1 for all runs.",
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
        help="Recompute existing *_eval_test.json files.",
    )
    return parser.parse_args()


def _case_to_output(result: Dict[str, Any]) -> Dict[str, Any]:
    return {"ret_code": result.get("ret_code")}


def _failed_before(result: Dict[str, Any]) -> bool:
    return bool(result.get("succeed")) and result.get("ret_code") in FAIL_RET_CODES


def _passed_after(result: Dict[str, Any]) -> bool:
    return bool(result.get("succeed")) and result.get("ret_code") == PASS_RET_CODE


def evaluate_test_patch(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        test_patch: str,
) -> Dict[str, Any]:
    test_files = extract_test_files(test_patch)
    test_patch_non_empty = bool(test_patch.strip())

    if not test_patch_non_empty or not test_files:
        before = {
            "succeed": False,
            "ret_code": -1,
        }
        after = {
            "succeed": False,
            "ret_code": -1,
        }
    else:
        before = container.eval_patches(
            test_patch=test_patch,
            test_files=test_files,
            code_patch="",
            mode="official",
        )
        after = container.eval_patches(
            test_patch=test_patch,
            test_files=test_files,
            code_patch=dataset_item["patch"],
            mode="official",
        )

    failed_before = _failed_before(before)
    passed_after = _passed_after(after)

    return {
        "test_patch_non_empty": test_patch_non_empty,
        "test_eval": {
            "reproducing": failed_before and passed_after,
            "failed_before": failed_before,
            "passed_after": passed_after,
            "before": _case_to_output(before),
            "after": _case_to_output(after),
        },
    }


def evaluate_action(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        action_path: str,
) -> Dict[str, Any]:
    action = read_json(action_path)
    result = evaluate_test_patch(
        container=container,
        dataset_item=dataset_item,
        test_patch=action.get("test_patch", "") or "",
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
    result = evaluate_test_patch(
        container=container,
        dataset_item=dataset_item,
        test_patch=final_result.get("final_test_patch", final_result.get("test_patch", "")) or "",
    )
    result.update(
        {
            "result_file": result_path,
        }
    )
    return result


def _update_final_summary(summary: Dict[str, Any], final_eval_result: Dict[str, Any]) -> None:
    if bool(final_eval_result.get("test_eval", {}).get("reproducing")):
        summary["final_test_reproducing_count"] += 1
    else:
        summary["final_test_non_reproducing_count"] += 1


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

    log_path = os.path.join(log_instance_dir, "evaluate_traj_test.log")
    logger = build_logger(
        log_file=log_path,
        logger_name=f"evaluate_traj_test.{threading.get_ident()}.{index}.{instance_id}",
    )

    summary: Dict[str, Any] = {
        "index": index,
        "instance_id": instance_id,
        "repo": dataset_item["repo"],
        "run_count": 0,
        "action_count": 0,
        "action_skipped_existing_count": 0,
        "action_test_reproducing_count": 0,
        "action_test_non_reproducing_count": 0,
        "final_result_count": 0,
        "final_skipped_existing_count": 0,
        "final_test_reproducing_count": 0,
        "final_test_non_reproducing_count": 0,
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
                summary["action_count"] += 1
                eval_path = action_path[:-5] + "_eval_test.json"
                if os.path.exists(eval_path) and not overwrite:
                    summary["action_skipped_existing_count"] += 1
                    if bool(read_json(eval_path).get("test_eval", {}).get("reproducing")):
                        summary["action_test_reproducing_count"] += 1
                    else:
                        summary["action_test_non_reproducing_count"] += 1
                    continue
                pending_actions.append((run_id, action_path, eval_path))

            result_path = os.path.join(run_dir, "result.json")
            if os.path.exists(result_path):
                summary["final_result_count"] += 1
                result_eval_path = os.path.join(run_dir, "result_eval_test.json")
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
            run_name=f"evaluate_traj_test_{run_name}_{instance_id}_{selected_run_id}",
            commit=dataset_item["base_commit"],
            logger=logger,
        )

        for run_id, action_path, eval_path in pending_actions:
            eval_result = evaluate_action(container, dataset_item, action_path)
            eval_result["instance_id"] = instance_id
            eval_result["run_id"] = run_id
            write_json(eval_path, eval_result)
            if bool(eval_result.get("test_eval", {}).get("reproducing")):
                summary["action_test_reproducing_count"] += 1
            else:
                summary["action_test_non_reproducing_count"] += 1

        for run_id, result_path, result_eval_path in pending_finals:
            final_eval_result = evaluate_final_result(container, dataset_item, result_path)
            final_eval_result["instance_id"] = instance_id
            final_eval_result["run_id"] = run_id
            write_json(result_eval_path, final_eval_result)
            _update_final_summary(summary, final_eval_result)

    except Exception as exc:
        logger.exception("Failed to evaluate instance tests")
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
        self._tqdm = tqdm(total=total, desc="Evaluate tests", unit="instance")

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
        "action_count": sum(item["action_count"] for item in summaries),
        "action_skipped_existing_count": sum(item["action_skipped_existing_count"] for item in summaries),
        "action_test_reproducing_count": sum(item["action_test_reproducing_count"] for item in summaries),
        "action_test_non_reproducing_count": sum(item["action_test_non_reproducing_count"] for item in summaries),
        "final_result_count": sum(item["final_result_count"] for item in summaries),
        "final_skipped_existing_count": sum(item["final_skipped_existing_count"] for item in summaries),
        "final_test_reproducing_count": sum(item["final_test_reproducing_count"] for item in summaries),
        "final_test_non_reproducing_count": sum(item["final_test_non_reproducing_count"] for item in summaries),
    }

    summary_path = os.path.join(results_root, "evaluate_traj_test_summary.json")
    write_json(summary_path, report)
    print(json.dumps(
        {
            "summary_path": summary_path,
            "total_instances": report["total_instances"],
            "run_count": report["run_count"],
            "action_count": report["action_count"],
            "action_test_reproducing_count": report["action_test_reproducing_count"],
            "action_test_non_reproducing_count": report["action_test_non_reproducing_count"],
            "final_result_count": report["final_result_count"],
            "final_test_reproducing_count": report["final_test_reproducing_count"],
            "final_test_non_reproducing_count": report["final_test_non_reproducing_count"],
            "error_count": report["error_count"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
