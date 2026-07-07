import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from evaluate_traj import (
    DEFAULT_DATASET_PATH,
    build_logger,
    find_run_dirs,
    load_dataset,
    write_json,
)
from evaluate_traj_test import FAIL_RET_CODES, PASS_RET_CODE
from utils.docker_container import DockerContainer, extract_test_files
from utils.file_utils import create_dirs, read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate whether final code patches and final test patches agree."
    )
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
        help="Recompute existing result_agreement.json files.",
    )
    return parser.parse_args()


def _case_to_output(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "succeed": bool(result.get("succeed")),
        "ret_code": result.get("ret_code"),
    }


def code_label(eval_data: Dict[str, Any]) -> str:
    code_eval = eval_data.get("code_eval") or {}
    if code_eval.get("resolved"):
        return "resolved"

    fail_to_pass = bool(code_eval.get("fail_to_pass_tests_resolved"))
    pass_to_pass = bool(code_eval.get("pass_to_pass_tests_resolved"))
    if not fail_to_pass and pass_to_pass:
        return "failed-fix"
    if fail_to_pass and not pass_to_pass:
        return "failed-regression"
    return "failed-both"


def test_label(eval_test_data: Dict[str, Any]) -> str:
    test_eval = eval_test_data.get("test_eval")
    if not isinstance(test_eval, dict):
        return "others"

    before_ret_code = (test_eval.get("before") or {}).get("ret_code")
    after_ret_code = (test_eval.get("after") or {}).get("ret_code")

    before_passed = before_ret_code == PASS_RET_CODE
    before_failed = before_ret_code in FAIL_RET_CODES
    after_passed = after_ret_code == PASS_RET_CODE
    after_failed = after_ret_code in FAIL_RET_CODES

    if not (before_passed or before_failed) or not (after_passed or after_failed):
        return "others"
    if before_failed and after_passed:
        return "reproducing"
    if before_passed and after_passed:
        return "non-reproducing"
    if before_failed and after_failed:
        return "mis-reproducing"
    return "wrong-regression"


def _load_existing_final_labels(run_dir: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "code_eval_available": False,
        "test_eval_available": False,
        "code_label": "missing",
        "test_label": "missing",
        "code_resolved": False,
        "test_reproducing": False,
    }

    result_eval_path = os.path.join(run_dir, "result_eval.json")
    if os.path.exists(result_eval_path):
        eval_data = read_json(result_eval_path)
        c_label = code_label(eval_data)
        result.update(
            {
                "code_eval_available": True,
                "code_label": c_label,
                "code_resolved": c_label == "resolved",
                "result_eval_file": result_eval_path,
            }
        )

    result_eval_test_path = os.path.join(run_dir, "result_eval_test.json")
    if os.path.exists(result_eval_test_path):
        eval_test_data = read_json(result_eval_test_path)
        t_label = test_label(eval_test_data)
        result.update(
            {
                "test_eval_available": True,
                "test_label": t_label,
                "test_reproducing": t_label == "reproducing",
                "result_eval_test_file": result_eval_test_path,
            }
        )

    result["both_independently_correct"] = bool(
        result["code_resolved"] and result["test_reproducing"]
    )
    return result


def _final_patch(final_result: Dict[str, Any], final_key: str, fallback_key: str) -> str:
    return final_result.get(final_key, final_result.get(fallback_key, "")) or ""


def evaluate_final_agreement(
        container: DockerContainer,
        dataset_item: Dict[str, Any],
        result_path: str,
) -> Dict[str, Any]:
    final_result = read_json(result_path)
    code_patch = _final_patch(final_result, "final_code_patch", "code_patch")
    test_patch = _final_patch(final_result, "final_test_patch", "test_patch")
    test_files = extract_test_files(test_patch)

    code_patch_non_empty = bool(code_patch.strip())
    test_patch_non_empty = bool(test_patch.strip())
    if not code_patch_non_empty or not test_patch_non_empty or not test_files:
        run_result = {
            "succeed": False,
            "ret_code": -1,
            "stdout": "",
            "stderr": "Code patch, test patch, and extracted test files must all be non-empty.",
        }
    else:
        run_result = container.eval_patches(
            test_patch=test_patch,
            test_files=test_files,
            code_patch=code_patch,
            mode="official",
        )

    passed = bool(run_result.get("succeed")) and run_result.get("ret_code") == PASS_RET_CODE
    failed = bool(run_result.get("succeed")) and run_result.get("ret_code") in FAIL_RET_CODES

    run_dir = os.path.dirname(result_path)
    independent = _load_existing_final_labels(run_dir)

    return {
        "code_patch_non_empty": code_patch_non_empty,
        "test_patch_non_empty": test_patch_non_empty,
        "test_files": test_files,
        "agreement": {
            "passed": passed,
            "failed": failed,
            "succeed": bool(run_result.get("succeed")),
            "ret_code": run_result.get("ret_code"),
            "case": _case_to_output(run_result),
        },
        "independent": independent,
        "result_file": result_path,
        "status": final_result.get("status"),
        "finished": final_result.get("finished"),
        "finish_reason": final_result.get("finish_reason"),
        "task_finished": final_result.get("task_finished"),
        "instance_id": dataset_item["instance_id"],
    }


def _update_final_summary(summary: Dict[str, Any], final_eval_result: Dict[str, Any]) -> None:
    agreement = final_eval_result.get("agreement") or {}
    independent = final_eval_result.get("independent") or {}

    if bool(agreement.get("passed")):
        summary["final_agreement_passed_count"] += 1
    else:
        summary["final_agreement_not_passed_count"] += 1

    if bool(independent.get("both_independently_correct")):
        summary["final_both_independently_correct_count"] += 1
    else:
        summary["final_both_independently_incorrect_count"] += 1

    if bool(agreement.get("passed")) and not bool(independent.get("both_independently_correct")):
        summary["final_false_agreement_count"] += 1

    if (
            bool(agreement.get("passed"))
            and not bool(independent.get("code_resolved"))
            and not bool(independent.get("test_reproducing"))
    ):
        summary["final_both_false_agreement_count"] += 1

    if not bool(agreement.get("passed")):
        return

    code_good = bool(independent.get("code_resolved"))
    test_good = bool(independent.get("test_reproducing"))
    if not code_good and not test_good:
        summary["final_agreement_code_bad_test_bad_count"] += 1
    elif not code_good and test_good:
        summary["final_agreement_code_bad_test_good_count"] += 1
    elif code_good and not test_good:
        summary["final_agreement_code_good_test_bad_count"] += 1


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

    log_path = os.path.join(log_instance_dir, "evaluate_agreement.log")
    logger = build_logger(
        log_file=log_path,
        logger_name=f"evaluate_agreement.{threading.get_ident()}.{index}.{instance_id}",
    )

    summary: Dict[str, Any] = {
        "index": index,
        "instance_id": instance_id,
        "repo": dataset_item["repo"],
        "run_count": 0,
        "final_result_count": 0,
        "final_skipped_existing_count": 0,
        "final_agreement_passed_count": 0,
        "final_agreement_not_passed_count": 0,
        "final_both_independently_correct_count": 0,
        "final_both_independently_incorrect_count": 0,
        "final_false_agreement_count": 0,
        "final_both_false_agreement_count": 0,
        "final_agreement_code_bad_test_bad_count": 0,
        "final_agreement_code_bad_test_good_count": 0,
        "final_agreement_code_good_test_bad_count": 0,
        "status": "success",
        "error": "",
    }

    run_dirs = find_run_dirs(instance_dir, selected_run_id)
    summary["run_count"] = len(run_dirs)
    if len(run_dirs) == 0:
        return summary

    pending_finals: List[Tuple[int, str, str]] = []
    container = None
    try:
        for run_id, run_dir in run_dirs:
            result_path = os.path.join(run_dir, "result.json")
            if not os.path.exists(result_path):
                continue

            summary["final_result_count"] += 1
            agreement_path = os.path.join(run_dir, "result_agreement.json")
            if os.path.exists(agreement_path) and not overwrite:
                summary["final_skipped_existing_count"] += 1
                _update_final_summary(summary, read_json(agreement_path))
            else:
                pending_finals.append((run_id, result_path, agreement_path))

        if not pending_finals:
            return summary

        container = DockerContainer(
            instance_id=instance_id,
            repo_name=dataset_item["repo"],
            run_name=f"evaluate_agreement_{run_name}_{instance_id}_{selected_run_id}",
            commit=dataset_item["base_commit"],
            logger=logger,
        )

        for run_id, result_path, agreement_path in pending_finals:
            final_eval_result = evaluate_final_agreement(container, dataset_item, result_path)
            final_eval_result["run_id"] = run_id
            write_json(agreement_path, final_eval_result)
            _update_final_summary(summary, final_eval_result)

    except Exception as exc:
        logger.exception("Failed to evaluate agreement")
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
        self._tqdm = tqdm(total=total, desc="Evaluate agreement", unit="instance")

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
        "final_agreement_passed_count": sum(item["final_agreement_passed_count"] for item in summaries),
        "final_agreement_not_passed_count": sum(item["final_agreement_not_passed_count"] for item in summaries),
        "final_both_independently_correct_count": sum(
            item["final_both_independently_correct_count"] for item in summaries
        ),
        "final_both_independently_incorrect_count": sum(
            item["final_both_independently_incorrect_count"] for item in summaries
        ),
        "final_false_agreement_count": sum(item["final_false_agreement_count"] for item in summaries),
        "final_both_false_agreement_count": sum(
            item["final_both_false_agreement_count"] for item in summaries
        ),
        "final_agreement_code_bad_test_bad_count": sum(
            item["final_agreement_code_bad_test_bad_count"] for item in summaries
        ),
        "final_agreement_code_bad_test_good_count": sum(
            item["final_agreement_code_bad_test_good_count"] for item in summaries
        ),
        "final_agreement_code_good_test_bad_count": sum(
            item["final_agreement_code_good_test_bad_count"] for item in summaries
        ),
    }

    summary_path = os.path.join(results_root, "evaluate_agreement_summary.json")
    write_json(summary_path, report)
    print(json.dumps(
        {
            "summary_path": summary_path,
            "total_instances": report["total_instances"],
            "run_count": report["run_count"],
            "final_result_count": report["final_result_count"],
            "final_agreement_passed_count": report["final_agreement_passed_count"],
            "final_agreement_not_passed_count": report["final_agreement_not_passed_count"],
            "final_both_independently_correct_count": report["final_both_independently_correct_count"],
            "final_false_agreement_count": report["final_false_agreement_count"],
            "final_both_false_agreement_count": report["final_both_false_agreement_count"],
            "final_agreement_code_bad_test_bad_count": report["final_agreement_code_bad_test_bad_count"],
            "final_agreement_code_bad_test_good_count": report["final_agreement_code_bad_test_good_count"],
            "final_agreement_code_good_test_bad_count": report["final_agreement_code_good_test_bad_count"],
            "error_count": report["error_count"],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
