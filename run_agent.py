import argparse
import json
import logging
import os
import shutil
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List
from tqdm import tqdm

from agents.guard import Guard
from agents.repo_agent import DEFAULT_MAX_GUARD_CALLS, RepoAgent
from base_replay import replay_base_run
from utils.docker_container import DockerContainer
from utils.file_utils import create_dirs, load_config, read_json
from utils.jsonl_utils import read_jsonl
from utils.litellm_api import LiteLLMAPI


DEFAULT_AGENT_NAME = "RepoAgent"
DEFAULT_DATASET_PATH = "data/dataset.jsonl"
REQUIRED_DATASET_FIELDS = [
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
]
EXTERNAL_LOGGER_NAMES = ("httpx", "httpcore", "openai")
_EXTERNAL_LOGGER_LOCK = threading.Lock()


class ThreadLogFilter(logging.Filter):
    def __init__(self, thread_id: int) -> None:
        super().__init__()
        self.thread_id = thread_id

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread == self.thread_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RepoAgent on dataset items in max_workers.")
    parser.add_argument("--run_name", required=True)

    parser.add_argument("--model_name", required=True, help="Model name used for inference.")
    parser.add_argument("--base_url", required=True, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api_key", required=True, help="API key for the model provider.")
    parser.add_argument(
        "--config",
        required=True,
        help="Config filename under config/ or an absolute/relative file path.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=1,
        help="Maximum number of max_workers agent runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for number of dataset items to run. 0 means all.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Start index in the dataset.",
    )
    parser.add_argument(
        "--run_id",
        default=0,
        type=int,
        help="Integer run id used to distinguish multiple samples of the same problem.",
    )
    parser.add_argument("--load_messages", action="store_true", help="Whether load existing unfinished messages.")
    parser.add_argument("--enable_guard", action="store_true")
    parser.add_argument(
        "--base_results",
        "--base_results_dir",
        dest="base_results",
        help=(
            "Optional reference results directory. Replay its trajectories "
            "without RepoAgent model calls until Guard rejects one."
        ),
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


def attach_external_file_loggers(log_file: str) -> List[logging.Handler]:
    thread_filter = ThreadLogFilter(threading.get_ident())
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers = []

    with _EXTERNAL_LOGGER_LOCK:
        for logger_name in EXTERNAL_LOGGER_NAMES:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.INFO)
            logger.propagate = False

            handler = logging.FileHandler(log_file, encoding="utf-8")
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            handler.addFilter(thread_filter)
            logger.addHandler(handler)
            handlers.append(handler)

    return handlers


def detach_external_file_loggers(handlers: List[logging.Handler]) -> None:
    with _EXTERNAL_LOGGER_LOCK:
        for logger_name in EXTERNAL_LOGGER_NAMES:
            logger = logging.getLogger(logger_name)
            for handler in handlers:
                if handler in logger.handlers:
                    logger.removeHandler(handler)

        for handler in handlers:
            handler.close()


def ensure_api_args(config: Dict[str, Any]) -> Dict[str, Any]:
    copied = json.loads(json.dumps(config))
    copied.setdefault(DEFAULT_AGENT_NAME, {})
    copied[DEFAULT_AGENT_NAME].setdefault("api_args", {})
    copied[DEFAULT_AGENT_NAME]["api_args"].setdefault("max_completion_tokens", 8192)
    return copied


def get_run_dir(results_root: str, instance_id: str, run_id: int) -> str:
    return os.path.join(results_root, instance_id, str(run_id))


def get_log_dir(logs_root: str, instance_id: str, run_id: int) -> str:
    return os.path.join(logs_root, instance_id, str(run_id))


def has_result_json(run_dir: str) -> bool:
    return os.path.isfile(os.path.join(run_dir, "result.json"))


def clear_dir_contents(dir_path: str) -> None:
    if not os.path.isdir(dir_path):
        return

    for entry in os.listdir(dir_path):
        entry_path = os.path.join(dir_path, entry)
        if os.path.isdir(entry_path):
            shutil.rmtree(entry_path)
        else:
            os.remove(entry_path)


class ProgressBar:
    def __init__(self, total: int) -> None:
        self.total = total
        self.current = 0
        self.lock = threading.Lock()
        self._tqdm = tqdm(total=total, desc="Progress", unit="task") if tqdm is not None else None

    def update(self, step: int = 1) -> None:
        with self.lock:
            self.current += step
            if self._tqdm is not None:
                self._tqdm.update(step)
                if self.current >= self.total:
                    self._tqdm.close()
                return

            print(f"Progress: {self.current}/{self.total}", flush=True)


def run_single_item(
        index: int,
        item: Dict[str, Any],
        config: Dict[str, Any],
        run_name: str,
        base_url: str,
        api_key: str,
        model_name: str,
        results_root: str,
        logs_root: str,
        run_id: int,
        enable_guard: bool,
        load_messages: bool,
        base_results: str = None,
) -> Dict[str, Any]:
    instance_id = item["instance_id"]
    run_dir = get_run_dir(results_root, instance_id, run_id)
    log_dir = get_log_dir(logs_root, instance_id, run_id)
    create_dirs(os.path.dirname(run_dir))
    create_dirs(run_dir)
    if not load_messages:
        clear_dir_contents(run_dir)
    create_dirs(run_dir)
    create_dirs(os.path.dirname(log_dir))
    create_dirs(log_dir)
    if not load_messages:
        clear_dir_contents(log_dir)
    create_dirs(log_dir)

    log_file = os.path.join(log_dir, "run.log")
    logger = build_logger(
        log_file=log_file,
        logger_name=f"run_agent.{threading.get_ident()}.{index}.{instance_id}.{run_id}",
    )
    external_log_handlers = attach_external_file_loggers(log_file)

    metadata = {
        "index": index,
        "run_id": run_id,
        "instance_id": instance_id,
        "repo": item.get("repo"),
        "model_name": model_name,
    }

    docker_container = None
    try:
        api = LiteLLMAPI(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            logger=logger,
        )
        docker_container = DockerContainer(
            instance_id=instance_id,
            repo_name=item["repo"],
            run_name=f"{run_name}_{instance_id}_{run_id}",
            commit=item["base_commit"],
            logger=logger,
        )
        effective_load_messages = load_messages
        has_existing_history = os.path.isfile(
            os.path.join(run_dir, f"{DEFAULT_AGENT_NAME}.jsonl")
        )
        if base_results and not has_existing_history:
            max_guard_calls = config[DEFAULT_AGENT_NAME].get(
                "max_guard_calls",
                DEFAULT_MAX_GUARD_CALLS,
            )
            if (
                    isinstance(max_guard_calls, bool)
                    or not isinstance(max_guard_calls, int)
                    or max_guard_calls < 0
            ):
                raise ValueError("max_guard_calls must be a non-negative integer.")
            replay_guard = Guard(
                run_id=f"{run_id}",
                issue_description=item["problem_statement"],
                api=api,
                docker_container=docker_container,
                result_dir=run_dir,
                config=config,
                logger=logger,
            )
            replay_result = replay_base_run(
                source_run=get_run_dir(base_results, instance_id, run_id),
                target_run=run_dir,
                guard=replay_guard,
                docker_container=docker_container,
                max_guard_calls=max_guard_calls,
                logger=logger,
            )
            metadata.update({
                "base_replay_mode": replay_result.mode,
                "base_guard_call_count": replay_result.guard_call_count,
                "base_replay_trigger": replay_result.trigger,
                "base_replay_reason": replay_result.reason,
            })
            if replay_result.reused_all:
                metadata.update(replay_result.base_result or {})
                metadata.update({
                    "status": "success",
                    "base_replay_mode": "reused_all",
                    "base_guard_call_count": replay_result.guard_call_count,
                    "base_replay_trigger": replay_result.trigger,
                })
                return metadata
            if replay_result.continue_agent:
                effective_load_messages = True

        agent = RepoAgent(
            run_id=f"{run_id}",
            issue_description=item["problem_statement"],
            api=api,
            docker_container=docker_container,
            result_dir=run_dir,
            config=config,
            logger=logger,
            enable_guard=enable_guard,
            load_messages=effective_load_messages,
        )
        agent_result = agent.run()

        metadata.update(
            {
                "status": "success",
                "finished": agent_result["finished"],
                "finish_reason": agent_result["finish_reason"],
                "task_finished": agent_result["task_finished"],
                "finished_tool_args": agent_result["finish_tool_args"],
                "finished_tool_response": agent_result["finish_tool_response"],
                "code_patch": agent_result["code_patch"],
                "test_patch": agent_result["test_patch"],
            }
        )
        return metadata
    except Exception as exc:
        metadata.update(
            {
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        logger.exception("Run failed")
        return metadata
    finally:
        if docker_container is not None:
            docker_container.close()
        detach_external_file_loggers(external_log_handlers)
        with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=4)


def main() -> None:
    args = parse_args()

    if args.max_workers <= 0:
        raise ValueError("--max_workers must be greater than 0.")
    if args.offset < 0:
        raise ValueError("--offset must be greater than or equal to 0.")
    if args.limit < 0:
        raise ValueError("--limit must be greater than or equal to 0.")
    if args.base_results and not args.enable_guard:
        raise ValueError("--base_results requires --enable_guard.")

    config = ensure_api_args(load_config(args.config))
    dataset = load_dataset(args.dataset)

    if args.offset:
        dataset = dataset[args.offset:]
    if args.limit:
        dataset = dataset[:args.limit]

    results_root = f"results_{args.run_name}"
    logs_root = f"logs_{results_root}"
    base_results = (
        str(Path(args.base_results).resolve())
        if args.base_results
        else None
    )
    if base_results and not os.path.isdir(base_results):
        raise FileNotFoundError(f"Base results directory not found: {base_results}")
    if base_results and os.path.abspath(base_results) == os.path.abspath(results_root):
        raise ValueError("--base_results must differ from the output results directory.")
    create_dirs(results_root)
    create_dirs(logs_root)

    summary = {
        "config": args.config,
        "dataset": args.dataset,
        "results_root": results_root,
        "logs_root": logs_root,
        "run_id": args.run_id,
        "max_workers": args.max_workers,
        "model_name": args.model_name,
        "base_results": base_results,
        "total_items": len(dataset),
        "skipped_runs": [],
        "runs": [],
    }

    runnable_items = []
    for index, item in enumerate(dataset):
        actual_index = args.offset + index
        instance_id = item["instance_id"]
        run_dir = get_run_dir(results_root, instance_id, args.run_id)
        log_dir = get_log_dir(logs_root, instance_id, args.run_id)

        if has_result_json(run_dir):
            summary["skipped_runs"].append(
                {
                    "index": actual_index,
                    "instance_id": instance_id,
                    "repo": item.get("repo"),
                    "status": "skipped",
                    "reason": "result.json exists",
                }
            )
            continue

        if os.path.isdir(run_dir) and not args.load_messages:
            clear_dir_contents(run_dir)
        if os.path.isdir(log_dir) and not args.load_messages:
            clear_dir_contents(log_dir)
        runnable_items.append((actual_index, item))

    progress = ProgressBar(total=len(dataset))
    for _ in summary["skipped_runs"]:
        progress.update()

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_index = {
            executor.submit(
                run_single_item,
                actual_index,
                item,
                config,
                args.run_name,
                args.base_url,
                args.api_key,
                args.model_name,
                results_root,
                logs_root,
                args.run_id,
                args.enable_guard,
                args.load_messages,
                base_results,
            ): actual_index
            for actual_index, item in runnable_items
        }

        for future in as_completed(future_to_index):
            summary["runs"].append(future.result())
            progress.update()

    summary["skipped_runs"].sort(key=lambda item: item["index"])
    summary["runs"].sort(key=lambda item: item["index"])
    summary["success_count"] = sum(1 for item in summary["runs"] if item["status"] == "success")
    summary["error_count"] = sum(1 for item in summary["runs"] if item["status"] == "error")
    summary["skipped_count"] = len(summary["skipped_runs"])

    summary_path = os.path.join(results_root, f"summary_run_{args.run_id}.json")
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(json.dumps({
        "summary_path": summary_path,
        "total_items": summary["total_items"],
        "success_count": summary["success_count"],
        "error_count": summary["error_count"],
        "skipped_count": summary["skipped_count"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
