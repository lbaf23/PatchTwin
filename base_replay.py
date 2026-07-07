"""Replay a reference RepoAgent trajectory until Guard rejects it."""

import copy
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents.guard import Guard
from migrate_results import (
    Action,
    find_tool_result_record,
    is_guard_eligible,
    load_actions,
    read_jsonl_tolerant,
    updated_reproduction_test_file,
    write_jsonl,
)
from utils.docker_container import DockerContainer
from utils.file_utils import write_json


AGENT_NAME = "RepoAgent"
POSITIONED_FILE_RE = re.compile(r"^\[(\d+)\]-(\d+)-.*\.json$")


@dataclass
class BaseReplayResult:
    mode: str
    guard_call_count: int = 0
    base_result: Optional[Dict[str, Any]] = None
    trigger: str = ""
    reason: str = ""

    @property
    def reused_all(self) -> bool:
        return self.mode == "reused_all"

    @property
    def continue_agent(self) -> bool:
        return self.mode == "continue_agent"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    return value if isinstance(value, dict) else {}


def _write_action(path: Path, action: Dict[str, Any]) -> None:
    write_json(str(path), action)


def _copy_action_prefix(
        source_actions: Path,
        target_actions: Path,
        boundary: Tuple[int, int],
) -> None:
    if target_actions.exists():
        shutil.rmtree(target_actions)
    target_actions.mkdir(parents=True, exist_ok=True)
    if not source_actions.is_dir():
        return
    for path in source_actions.iterdir():
        if not path.is_file():
            continue
        match = POSITIONED_FILE_RE.fullmatch(path.name)
        if match is None:
            continue
        position = int(match.group(1)), int(match.group(2))
        if position <= boundary:
            shutil.copy2(path, target_actions / path.name)


def _messages_through(source_run: Path, trigger: Action) -> List[Dict[str, Any]]:
    records = read_jsonl_tolerant(source_run / f"{AGENT_NAME}.jsonl")
    result_index = find_tool_result_record(records, trigger)
    if result_index is None:
        raise ValueError(
            f"Could not find completed tool result for {trigger.path.name}."
        )
    retained = copy.deepcopy(records[:result_index + 1])
    for record in reversed(retained[:result_index]):
        if record.get("step") != trigger.step:
            continue
        message = record.get("message") or {}
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls") or []
        if trigger.tool_index < len(tool_calls):
            message["tool_calls"] = tool_calls[:trigger.tool_index + 1]
        break
    return retained


def _materialize_prefix(
        source_run: Path,
        target_run: Path,
        trigger: Action,
        guard_actions: Dict[str, Dict[str, Any]],
) -> None:
    target_run.mkdir(parents=True, exist_ok=True)
    _copy_action_prefix(
        source_run / "actions",
        target_run / "actions",
        trigger.position,
    )
    for filename, action in guard_actions.items():
        target_path = target_run / "actions" / filename
        if target_path.exists():
            _write_action(target_path, action)
    write_jsonl(
        target_run / f"{AGENT_NAME}.jsonl",
        _messages_through(source_run, trigger),
    )
    for filename in (
            f"{AGENT_NAME}.messages_state.json",
            f"{AGENT_NAME}.resume_state.json",
            "result.json",
    ):
        path = target_run / filename
        if path.exists():
            path.unlink()


def _copy_complete_run(
        source_run: Path,
        target_run: Path,
        guard_actions: Dict[str, Dict[str, Any]],
) -> None:
    target_run.mkdir(parents=True, exist_ok=True)
    preserved_names = {"guard", "Guard.jsonl", "Guard.messages_state.json"}
    for source in source_run.iterdir():
        if source.name in preserved_names:
            continue
        target = target_run / source.name
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
    for filename, action in guard_actions.items():
        target_path = target_run / "actions" / filename
        if target_path.exists():
            _write_action(target_path, action)


def _change_patch_state(
        docker_container: DockerContainer,
        current: Tuple[str, str],
        target: Tuple[str, str],
) -> Tuple[str, str]:
    for patch in current:
        if not patch.strip():
            continue
        ret_code, _, stderr = docker_container.clean_patch(patch)
        if ret_code != 0:
            raise RuntimeError(f"Failed to clean replay patch: {stderr.strip()}")
    for patch in target:
        if not patch.strip():
            continue
        ret_code, _, stderr = docker_container.restore_patch(patch)
        if ret_code != 0:
            raise RuntimeError(f"Failed to apply replay patch: {stderr.strip()}")
    return target


def replay_base_run(
        source_run: str,
        target_run: str,
        guard: Guard,
        docker_container: DockerContainer,
        max_guard_calls: int,
        logger,
) -> BaseReplayResult:
    source = Path(source_run)
    target = Path(target_run)
    if not source.is_dir():
        return BaseReplayResult("no_base", reason="base run directory is missing")

    actions = load_actions(source / "actions")
    result_path = source / "result.json"
    base_result = _load_json(result_path) if result_path.is_file() else None
    base_completed = bool(base_result and base_result.get("status") == "success")
    if not actions:
        if base_completed:
            _copy_complete_run(source, target, {})
            return BaseReplayResult("reused_all", base_result=base_result)
        return BaseReplayResult("no_base", reason="base run has no actions")

    reproduction_test_file = ""
    current_patches = ("", "")
    guard_call_count = 0
    guard_actions: Dict[str, Dict[str, Any]] = {}
    latest_guard_trigger: Optional[Action] = None

    try:
        for action in actions:
            reproduction_test_file = updated_reproduction_test_file(
                reproduction_test_file,
                action,
            )
            if action.kind != "run_test":
                continue

            # Every run_test is a concrete state boundary in the base
            # trajectory, even when it does not invoke Guard.
            target_patches = (
                str(action.data.get("code_patch") or ""),
                str(action.data.get("test_patch") or ""),
            )
            current_patches = _change_patch_state(
                docker_container,
                current_patches,
                target_patches,
            )

            original_result = action.data.get("original_result") or {}
            should_guard = bool(
                guard_call_count < max_guard_calls
                and is_guard_eligible(action, reproduction_test_file)
            )
            if not should_guard:
                continue

            latest_guard_trigger = action
            _materialize_prefix(source, target, action, guard_actions)
            replay_action = copy.deepcopy(action.data)
            guard_call_count += 1
            guard_successful = None
            code_check_successful = None
            try:
                response = guard.check_level1(
                    test_file=original_result["test_file"],
                    code_patch=target_patches[0],
                    test_patch=target_patches[1],
                    step=action.step,
                )
                guard_result = response.get("guard_result") or {}
                guard_successful = not (
                    guard_result.get("reject", False) is True
                )
                replay_action["guard_result"] = guard_result
                replay_action["guard_successful"] = guard_successful
                replay_action["guard_content"] = response.get("guard_content", "")
            except Exception as error:
                logger.exception("Guard reproduction check failed during base replay.")
                replay_action["guard_error"] = str(error)

            try:
                check_response = guard.check_level2(
                    test_file=original_result["test_file"],
                    code_patch=target_patches[0],
                    step=action.step,
                )
                code_check_result = check_response.get("guard_result") or {}
                code_check_successful = not (
                    code_check_result.get("reject", False) is True
                )
                replay_action["code_check_result"] = code_check_result
                replay_action["code_check_successful"] = code_check_successful
                replay_action["code_check_content"] = check_response.get(
                    "guard_content",
                    "",
                )
            except Exception as error:
                logger.exception("Guard code check failed during base replay.")
                replay_action["code_check_error"] = str(error)

            guard_actions[action.path.name] = replay_action
            _write_action(target / "actions" / action.path.name, replay_action)
            # Only an explicit rejection may affect trajectory reuse. Guard
            # exceptions and malformed/indeterminate responses are fail-open:
            # retain their audit data and continue replaying the base run.
            rejection_reason = None
            if guard_successful is False:
                rejection_reason = "guard_rejected"
            elif code_check_successful is False:
                rejection_reason = "code_check_rejected"
            if rejection_reason is not None:
                current_patches = _change_patch_state(
                    docker_container,
                    current_patches,
                    ("", ""),
                )
                return BaseReplayResult(
                    "continue_agent",
                    guard_call_count=guard_call_count,
                    trigger=action.path.name,
                    reason=rejection_reason,
                )

        current_patches = _change_patch_state(
            docker_container,
            current_patches,
            ("", ""),
        )
        if base_completed:
            _copy_complete_run(source, target, guard_actions)
            write_json(str(target / "base_replay.json"), {
                "mode": "reused_all",
                "guard_call_count": guard_call_count,
                "max_guard_calls": max_guard_calls,
                "guard_limit_reached": guard_call_count >= max_guard_calls,
            })
            return BaseReplayResult(
                "reused_all",
                guard_call_count=guard_call_count,
                base_result=base_result,
                trigger=(latest_guard_trigger.path.name if latest_guard_trigger else ""),
            )

        if latest_guard_trigger is not None:
            _materialize_prefix(source, target, latest_guard_trigger, guard_actions)
            return BaseReplayResult(
                "continue_agent",
                guard_call_count=guard_call_count,
                trigger=latest_guard_trigger.path.name,
                reason="base_run_incomplete",
            )
        return BaseReplayResult("no_base", reason="base run is incomplete")
    except Exception:
        try:
            _change_patch_state(docker_container, current_patches, ("", ""))
        except Exception:
            logger.exception("Failed to restore repository after base replay error.")
        raise
