"""Migrate RepoAgent results for Guard-enabled continuation.

The first completed ``run_test`` that targets the reproduction test, has
non-empty code and test patches, and has ``ret_code == 0`` is the cut point.
The migrated run is retained through that tool result, while everything after
it is removed. On continuation, RepoAgent runs the pending Guard check before
asking the coding agent to proceed.
"""

import argparse
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


AGENT_NAME = "RepoAgent"
DEFAULT_RUN_ID = "0"
ACTION_RE = re.compile(r"^\[(\d+)\]-(\d+)-([a-z_]+)\.json$")
POSITIONED_FILE_RE = re.compile(r"^\[(\d+)\]-(\d+)-.*\.json$")


@dataclass
class Action:
    path: Path
    step: int
    tool_index: int
    kind: str
    data: Dict[str, Any]

    @property
    def position(self) -> Tuple[int, int]:
        return self.step, self.tool_index


@dataclass
class MigrationResult:
    instance_id: str
    run_id: str
    status: str
    reason: str = ""
    trigger: str = ""
    full_eval_results_migrated: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy RepoAgent results and truncate runs at the first "
            "reproduction-test run_test that would invoke Guard."
        )
    )
    parser.add_argument(
        "source_results",
        help="Existing results directory, e.g. results_gpt-5-mini__100.",
    )
    parser.add_argument(
        "destination_results",
        nargs="?",
        help="Destination directory. Defaults to <source>__guard.",
    )
    parser.add_argument(
        "--run-id",
        default=DEFAULT_RUN_ID,
        help="Run id subdirectory to migrate (default: 0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing destination directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
    os.replace(temporary_path, path)


def load_actions(actions_dir: Path) -> List[Action]:
    actions = []
    if not actions_dir.is_dir():
        return actions
    for path in actions_dir.iterdir():
        match = ACTION_RE.fullmatch(path.name)
        if match is None:
            continue
        try:
            data = load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        kind = data.get("action")
        if not isinstance(kind, str) or not kind:
            # Per-action evaluation files share the same numeric filename
            # prefix but are not agent tool actions.
            continue
        filename_kind = match.group(3)
        if filename_kind != kind and not (
                filename_kind == "auto_rollback" and kind == "rollback"
        ):
            continue
        actions.append(Action(
            path=path,
            step=int(match.group(1)),
            tool_index=int(match.group(2)),
            kind=kind,
            data=data,
        ))
    return sorted(actions, key=lambda action: (
        action.step,
        action.tool_index,
        action.path.name,
    ))


def successful_run_test(action: Action) -> bool:
    return action.kind == "run_test" and action.data.get("succeed") is True


def run_test_file(action: Action) -> str:
    original_result = action.data.get("original_result") or {}
    value = original_result.get("test_file")
    return os.path.normpath(value) if isinstance(value, str) and value else ""


def updated_reproduction_test_file(
        current: str,
        action: Action,
) -> str:
    if action.data.get("succeed") is not True:
        return current
    args = action.data.get("args") or {}
    if action.kind == "create_test_file":
        value = args.get("path")
    elif action.kind == "move_test_file":
        value = args.get("new_path")
    else:
        return current
    return os.path.normpath(value) if isinstance(value, str) and value else current


def is_reproduction_run_test(action: Action, reproduction_test_file: str) -> bool:
    if not successful_run_test(action):
        return False
    target = run_test_file(action)
    if reproduction_test_file:
        return bool(target and target == reproduction_test_file)
    # Compatibility for old result sets missing their create/move artifacts.
    return action.data.get("is_reproduction_test_file") is True


def is_guard_eligible(action: Action, reproduction_test_file: str) -> bool:
    """Mirror RepoAgent's complete Guard trigger contract."""
    original_result = action.data.get("original_result") or {}
    code_patch = action.data.get("code_patch")
    test_patch = action.data.get("test_patch")
    return bool(
        is_reproduction_run_test(action, reproduction_test_file)
        and original_result.get("ret_code") == 0
        and isinstance(code_patch, str)
        and code_patch.strip()
        and isinstance(test_patch, str)
        and test_patch.strip()
    )


def find_first_guard_boundary(actions: List[Action]) -> Optional[Action]:
    """Return the first action matching RepoAgent's Guard trigger."""
    reproduction_test_file = ""
    for action in actions:
        reproduction_test_file = updated_reproduction_test_file(
            reproduction_test_file,
            action,
        )
        if is_guard_eligible(action, reproduction_test_file):
            return action
    return None


def read_jsonl_tolerant(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break
            if isinstance(record, dict):
                records.append(record)
    return records


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary_path, path)


def find_tool_result_record(
        records: List[Dict[str, Any]],
        checkpoint: Action,
) -> Optional[int]:
    target_call_id = None
    for record_index, record in enumerate(records):
        if record.get("step") != checkpoint.step:
            continue
        message = record.get("message") or {}
        if message.get("role") == "assistant":
            tool_calls = message.get("tool_calls") or []
            if checkpoint.tool_index < len(tool_calls):
                candidate = tool_calls[checkpoint.tool_index]
                if candidate.get("function", {}).get("name") == "run_test":
                    target_call_id = candidate.get("id")
            if target_call_id is None:
                matching_calls = [
                    call for call in tool_calls
                    if call.get("function", {}).get("name") == "run_test"
                ]
                if len(matching_calls) == 1:
                    target_call_id = matching_calls[0].get("id")
        elif (
                target_call_id is not None
                and message.get("role") == "tool"
                and message.get("tool_call_id") == target_call_id
        ):
            return record_index
    return None


def validate_truncation(run_dir: Path, checkpoint: Action) -> None:
    messages_path = run_dir / f"{AGENT_NAME}.jsonl"
    if not messages_path.is_file():
        raise ValueError(f"Missing message log: {messages_path}")
    records = read_jsonl_tolerant(messages_path)
    if find_tool_result_record(records, checkpoint) is None:
        raise ValueError(
            "Could not find the checkpoint run_test tool result in "
            f"{messages_path}"
        )


def remove_positioned_files_after(directory: Path, boundary: Tuple[int, int]) -> None:
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = POSITIONED_FILE_RE.fullmatch(path.name)
        if match is None:
            continue
        position = int(match.group(1)), int(match.group(2))
        if position > boundary:
            path.unlink()


def truncate_run(run_dir: Path, checkpoint: Action) -> None:
    messages_path = run_dir / f"{AGENT_NAME}.jsonl"
    records = read_jsonl_tolerant(messages_path)
    result_record_index = find_tool_result_record(records, checkpoint)
    if result_record_index is None:
        raise ValueError(
            "Checkpoint validation changed unexpectedly while truncating "
            f"{messages_path}"
        )
    retained_records = records[:result_record_index + 1]
    # The triggering run_test may be followed by other calls in the same
    # assistant tool batch. Drop those unanswered calls from the retained
    # assistant message so the resumed conversation remains API-valid.
    for record in reversed(retained_records[:result_record_index]):
        if record.get("step") != checkpoint.step:
            continue
        message = record.get("message") or {}
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls") or []
        if checkpoint.tool_index < len(tool_calls):
            message["tool_calls"] = tool_calls[:checkpoint.tool_index + 1]
        break
    write_jsonl(messages_path, retained_records)

    boundary = checkpoint.position
    remove_positioned_files_after(run_dir / "actions", boundary)
    # A migrated trigger must be checked again on continuation, even if the
    # source was previously run with a Guard implementation.
    trigger_data = load_json(checkpoint.path)
    for key in (
            "guard_result",
            "guard_successful",
            "guard_content",
            "guard_error",
            "guard_feedback_delivered",
            "code_check_result",
            "code_check_successful",
            "code_check_content",
            "code_check_error",
    ):
        trigger_data.pop(key, None)
    write_json(checkpoint.path, trigger_data)
    guard_dir = run_dir / "guard"
    if guard_dir.exists():
        shutil.rmtree(guard_dir)

    # Force the legacy checkpoint recovery path.  Snapshots copied from a
    # newer source could otherwise point beyond the selected boundary.
    for filename in (
            f"{AGENT_NAME}.messages_state.json",
            f"{AGENT_NAME}.resume_state.json",
            "Guard.jsonl",
            "Guard.messages_state.json",
    ):
        path = run_dir / filename
        if path.exists():
            path.unlink()

    # These describe the old final state and must not make the migrated run
    # look complete. Per-action evaluations through the checkpoint are kept.
    for path in run_dir.glob("result*.json"):
        path.unlink()


def collect_run_dirs(results_dir: Path, run_id: str) -> List[Path]:
    return sorted(
        run_dir
        for run_dir in results_dir.glob(f"*/{run_id}")
        if run_dir.is_dir()
    )


def has_successful_result(run_dir: Path) -> bool:
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return False
    try:
        return load_json(result_path).get("status") == "success"
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def write_migration_marker(
        run_dir: Path,
        result: MigrationResult,
        continue_run: bool,
) -> None:
    write_json(run_dir / "migration.json", {
        **result.__dict__,
        "continue_run": continue_run,
    })


def migrate_run(run_dir: Path, run_id: str) -> MigrationResult:
    instance_id = run_dir.parent.name
    actions = load_actions(run_dir / "actions")
    trigger = find_first_guard_boundary(actions)
    if trigger is None:
        # The destination was created with copytree, so a trajectory which
        # never reaches Guard can reuse all final and per-action
        # evaluation artifacts only when its original run completed.
        completed = has_successful_result(run_dir)
        if not completed:
            for path in run_dir.glob("result*.json"):
                path.unlink()
        result = MigrationResult(
            instance_id,
            run_id,
            "fully_migrated",
            full_eval_results_migrated=completed,
        )
        write_migration_marker(
            run_dir,
            result,
            continue_run=not completed,
        )
        return result

    validate_truncation(run_dir, trigger)
    truncate_run(run_dir, trigger)
    result = MigrationResult(
        instance_id=instance_id,
        run_id=run_id,
        status="truncated",
        reason="first_guard_boundary",
        trigger=trigger.path.name,
    )
    write_migration_marker(run_dir, result, continue_run=True)
    return result


def destination_for(source: Path, requested: Optional[str]) -> Path:
    if requested:
        return Path(requested)
    return source.with_name(source.name + "__guard")


def main() -> None:
    args = parse_args()
    source = Path(args.source_results).resolve()
    destination = destination_for(source, args.destination_results).resolve()

    if not source.is_dir():
        raise SystemExit(f"Source results directory does not exist: {source}")
    if source == destination:
        raise SystemExit("Source and destination directories must differ.")
    if destination.exists():
        if not args.overwrite:
            raise SystemExit(
                f"Destination already exists: {destination}; use --overwrite "
                "to replace it."
            )
        shutil.rmtree(destination)

    shutil.copytree(source, destination)
    results = []
    errors = []
    for run_dir in collect_run_dirs(destination, str(args.run_id)):
        try:
            results.append(migrate_run(run_dir, str(args.run_id)))
        except Exception as error:
            errors.append(MigrationResult(
                instance_id=run_dir.parent.name,
                run_id=str(args.run_id),
                status="error",
                reason=str(error),
            ))

    all_results = results + errors
    summary = {
        "source_results": str(source),
        "destination_results": str(destination),
        "run_id": str(args.run_id),
        "total": len(all_results),
        "fully_migrated": sum(
            result.status == "fully_migrated" for result in all_results
        ),
        "truncated": sum(result.status == "truncated" for result in all_results),
        "full_eval_results_migrated": sum(
            result.full_eval_results_migrated for result in all_results
        ),
        "errors": sum(result.status == "error" for result in all_results),
        "runs": [result.__dict__ for result in all_results],
    }
    write_json(destination / "migration_summary.json", summary)

    print(json.dumps({
        key: summary[key]
        for key in (
            "source_results",
            "destination_results",
            "total",
            "fully_migrated",
            "truncated",
            "full_eval_results_migrated",
            "errors",
        )
    }, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
