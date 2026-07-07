from logging import Logger
from typing import Dict, List, Optional, Any, Tuple, Callable
import copy
import json
import os
import shutil

from tools import (
    list_dir,
    glob_file,
    grep_search,
    read_file,
    str_replace,
    finished,
    run_test,
    create_test_file,
    move_test_file,
)
from tools.base_tool import BaseTool
from tools.tool_constants import AgentResources

from utils.docker_container import DockerContainer
from utils.file_utils import write_json
from utils.litellm_api import LiteLLMAPI

from .base_agent import BaseAgent
from .guard import Guard


AGENT_NAME = "RepoAgent"
DEFAULT_MAX_GUARD_CALLS = 10


class RepoAgent(BaseAgent):
    def __init__(
            self,
            run_id: str,
            issue_description: str,
            api: LiteLLMAPI,
            docker_container: DockerContainer,
            result_dir: str,
            config: Dict,
            logger: Logger,
            enable_guard: bool = False,
            load_messages: bool = False,
    ):
        self.issue_description = issue_description
        self.docker_container = docker_container

        self.load_messages = load_messages
        self.action_storage_dir = os.path.join(result_dir, "actions")
        if not load_messages:
            shutil.rmtree(self.action_storage_dir, ignore_errors=True)
        os.makedirs(self.action_storage_dir, exist_ok=True)
        self.agent_resources = AgentResources()

        self.grep_search_tool = grep_search.GrepSearch(docker_container)
        self.glob_file_tool = glob_file.GlobFile(docker_container)
        self.list_dir_tool = list_dir.ListDir(docker_container)
        self.read_file_tool = read_file.ReadFile(docker_container)
        self.str_replace_tool = str_replace.StrReplace(docker_container, self.agent_resources)
        self.create_file_tool = create_test_file.CreateTestFile(docker_container, self.agent_resources)
        self.move_file_tool = move_test_file.MoveTestFile(docker_container, self.agent_resources)
        self.run_test_tool = run_test.RunTest(docker_container)
        self.finished_tool = finished.Finished()

        _, _, self.repo_tree_2 = self.list_dir_tool.run(
            path=self.docker_container.repo_root,
            max_depth=2,
            file_type="python",
            max_results=1000,
        )
        tools: List[BaseTool] = [
            self.grep_search_tool,
            self.glob_file_tool,
            self.read_file_tool,
            self.list_dir_tool,
            self.str_replace_tool,
            self.create_file_tool,
            self.move_file_tool,
            self.run_test_tool,
            self.finished_tool,
        ]
        super().__init__(
            AGENT_NAME,
            run_id,
            api,
            tools,
            result_dir,
            config,
            logger,
            load_messages=load_messages,
        )
        self.guard = None
        if enable_guard:
            self.guard = Guard(
                run_id=run_id,
                issue_description=issue_description,
                api=api,
                docker_container=docker_container,
                result_dir=result_dir,
                config=config,
                logger=logger,
            )
        self.max_guard_calls = config[AGENT_NAME].get(
            "max_guard_calls",
            DEFAULT_MAX_GUARD_CALLS,
        )
        if (
                isinstance(self.max_guard_calls, bool)
                or not isinstance(self.max_guard_calls, int)
                or self.max_guard_calls < 0
        ):
            raise ValueError("max_guard_calls must be a non-negative integer.")
        self._guard_call_count = 0
        self.final_code_patch, self.final_test_patch = "", ""
        self.step_tool_map = {}
        self.code_patch = ""
        self.test_patch = ""
        self._pending_guard_action = None
        self.resume_state_file = os.path.join(
            result_dir,
            f"{AGENT_NAME}.resume_state.json",
        )
        if load_messages and self.messages:
            self._load_resume_state()
        elif not load_messages and os.path.exists(self.resume_state_file):
            os.remove(self.resume_state_file)

    def run(self) -> Dict[str, Any]:
        system_prompt = f"""\
<ROLE>
You are an expert software engineer.
</ROLE>

<TASK>
- You will be provided with a GitHub repository and an issue description.
- Your task is to produce two final artifacts: a minimal code fix for the issue and a new reproduction test file that demonstrates the issue and validates the fix.
- There is no required order of operations. You may choose your own workflow and use the available tools as needed to inspect the repository, create the reproduction test file, modify code, run tests, and validate your changes.
- When you believe both artifacts are complete and correct, call the `{finished.TOOL_NAME}` tool.
</TASK>

<REQUIREMENTS>
**For the code fix:**
1. Fix the problem described in the issue.
2. Keep the fix minimal. Do not add new features, and do not perform unnecessary refactoring.
3. Do not break existing functionality. Relevant existing regression tests should pass, except for tests that are outdated or fail for reasons unrelated to the code fix.

**For the reproduction tests:**
1. The reproduction tests must demonstrate the problem described in the issue.
2. A good reproduction test should fail on the original buggy behavior and pass after the issue is fixed.
3. The tests must not introduce new feature requirements beyond the issue description.
4. The tests must be created in a new file located in the repository's test suite directory, and must follow the repository's existing test style, such as using test functions that start with `test_` and `assert` statements where appropriate. Do not create `print` debugging scripts or ad-hoc scripts as substitutes for tests.
</REQUIREMENTS>

<STRICT_RULES>
The following rules are strict requirements:

- Do not modify any existing test files.
- Only one test file may be created as the entry point for the issue reproduction tests. After creation, this file may be modified or moved as needed to update the tests.
- The `{run_test.TOOL_NAME}` tool does not show output from `print` statements. Do not rely on `print` statements to inspect values or validate behavior. To inspect an intermediate or actual value, include it in an assertion with a clear failure message, for example: `assert actual == expected, f"Expected xxx, but got xxx"`. When the assertion fails, the failure message after the comma will be shown.
</STRICT_RULES>

<REPOSITORY_OVERVIEW>
Below is the repository tree up to a depth of 2:

{self.repo_tree_2}
</REPOSITORY_OVERVIEW>
"""
        user_prompt = f"""\
<ISSUE_DESCRIPTION>
{self.issue_description}
</ISSUE_DESCRIPTION>
"""
        if not self.messages:
            self.set_system(system_prompt)
            self.append_user(user_prompt)

        self._process_pending_guard()

        after_tool_callbacks: Dict[str, Callable] = {
            grep_search.TOOL_NAME: self._after_call_grep_search,
            glob_file.TOOL_NAME: self._after_call_glob_file,
            read_file.TOOL_NAME: self._after_call_read_file,
            list_dir.TOOL_NAME: self._after_call_list_dir,
            str_replace.TOOL_NAME: self._after_call_str_replace,
            create_test_file.TOOL_NAME: self._after_call_create_test_file,
            move_test_file.TOOL_NAME: self._after_call_move_test_file,
            run_test.TOOL_NAME: self._after_call_run_test,
            finished.TOOL_NAME: self._after_call_finished,
        }
        response = self._run(
            finish_tool_names={finished.TOOL_NAME},
            before_tool_call_callback={},
            after_tool_call_callback=after_tool_callbacks
        )
        # Get final patch
        self.final_code_patch = self.docker_container.extract_code_patch()
        self.final_test_patch = self.docker_container.extract_test_patch()
        return {
            "finished": response["finished"],
            "finish_reason": response["finish_reason"],
            "finish_tool_args": response["finish_tool_args"],
            "finish_tool_response": response["finish_tool_response"],
            "task_finished": bool(response["finish_tool_args"].get("task_finished", False)),
            "code_patch": self.final_code_patch,
            "test_patch": self.final_test_patch,
            "final_code_patch": self.final_code_patch,
            "final_test_patch": self.final_test_patch,
        }

    def _save_resume_state(self) -> None:
        state = {
            "version": 2,
            "messages_jsonl_size": (
                os.path.getsize(self.messages_file)
                if os.path.exists(self.messages_file)
                else 0
            ),
            "messages": self.messages,
            "next_step": self._next_step_from_messages_log(),
            "no_tool_call_count": self._no_tool_call_count,
            "last_tool_call_signature": self._last_tool_call_signature,
            "repeated_tool_call_count": self._repeated_tool_call_count,
            "allow_analysis": self._allow_analysis,
            "code_patch": self.code_patch,
            "test_patch": self.test_patch,
            "test_file": self.agent_resources.test_file,
            "pending_guard_action": self._pending_guard_action,
            "guard_call_count": self._guard_call_count,
        }
        temporary_file = self.resume_state_file + ".tmp"
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False)
        os.replace(temporary_file, self.resume_state_file)

    def _next_step_from_messages_log(self) -> int:
        max_step = -1
        if os.path.exists(self.messages_file):
            with open(self.messages_file, "r", encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    step = record.get("step") if isinstance(record, dict) else None
                    if isinstance(step, int):
                        max_step = max(max_step, step)
        return max_step + 1

    def _load_resume_state(self) -> None:
        state = None
        if os.path.exists(self.resume_state_file):
            try:
                with open(self.resume_state_file, "r", encoding="utf-8") as file:
                    state = json.load(file)
            except (OSError, ValueError):
                self.logger.warning(
                    "Could not load RepoAgent resume state; trying the latest "
                    "run_test action instead."
                )

        embedded_messages = (
            isinstance(state, dict)
            and state.get("version") == 2
            and isinstance(state.get("messages"), list)
            and state.get("messages_jsonl_size")
            == os.path.getsize(self.messages_file)
        )
        exact_resume = embedded_messages or (
            isinstance(state, dict)
            and state.get("version") == 1
            and getattr(self, "loaded_message_snapshot", False)
            and state.get("messages_jsonl_size")
            == os.path.getsize(self.messages_file)
        )
        if embedded_messages:
            original_messages = self.messages
            self.messages = copy.deepcopy(state["messages"])
            incomplete_tool_tail = self._trim_incomplete_tool_tail()
            if incomplete_tool_tail:
                exact_resume = False
                self.messages = original_messages
        if not exact_resume:
            state = self._load_legacy_run_test_state()
        if not state:
            raise RuntimeError(
                "Cannot safely resume this legacy RepoAgent run: no completed "
                "run_test action with saved code/test patches was found."
            )

        if exact_resume and embedded_messages:
            self.step = int(state.get("next_step", self.step))
            self._no_tool_call_count = int(state.get("no_tool_call_count", 0))
            signature = state.get("last_tool_call_signature")
            self._last_tool_call_signature = (
                tuple(signature)
                if isinstance(signature, list) and len(signature) == 2
                else None
            )
            self._repeated_tool_call_count = int(
                state.get("repeated_tool_call_count", 0)
            )
            self._allow_analysis = bool(state.get("allow_analysis", False))

        self.code_patch = state.get("code_patch", "")
        self.test_patch = state.get("test_patch", "")
        self.agent_resources.test_file = state.get("test_file")
        self._pending_guard_action = state.get("pending_guard_action")
        self._guard_call_count = int(state.get("guard_call_count", 0))
        if not exact_resume:
            checkpoint_step = state["checkpoint_step"]
            checkpoint_tool_index = state["checkpoint_tool_index"]
            if not self.truncate_history_after_tool(
                    step=checkpoint_step,
                    tool_name=run_test.TOOL_NAME,
                    tool_index=checkpoint_tool_index,
            ):
                raise RuntimeError(
                    "Found a saved run_test action, but could not locate its "
                    "completed tool result in RepoAgent.jsonl."
                )
            self._remove_artifacts_after(
                checkpoint_step,
                checkpoint_tool_index,
            )
            self.rebuild_runtime_state_from_messages()
            self._save_message_state(next_step=self.step)
            self._pending_guard_action = state.get("pending_guard_action")
            self._guard_call_count = int(state.get("guard_call_count", 0))

        for patch_name, patch in (
                ("code", self.code_patch),
                ("test", self.test_patch),
        ):
            ret_code, _, stderr = self.docker_container.restore_patch(patch)
            if ret_code != 0:
                raise RuntimeError(
                    f"Failed to restore saved {patch_name} patch: {stderr.strip()}"
                )
        if not exact_resume:
            self._save_resume_state()

    def _load_legacy_run_test_state(self) -> Dict[str, Any]:
        """Recover old runs at their most recent durable run_test boundary."""
        candidates = []
        for filename in os.listdir(self.action_storage_dir):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(self.action_storage_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as file:
                    action = json.load(file)
            except (OSError, ValueError):
                continue
            if (
                    action.get("action") == "run_test"
                    and action.get("succeed") is True
                    and ("code_patch" in action or "test_patch" in action)
            ):
                expected_filename = (
                    f"[{action.get('step')}]-"
                    f"{action.get('tool_index')}-run_test.json"
                )
                if filename != expected_filename:
                    continue
                if not self._legacy_action_ran_reproduction_test(action):
                    continue
                if self.history_through_tool(
                        step=action.get("step", -1),
                        tool_name=run_test.TOOL_NAME,
                        tool_index=action.get("tool_index", -1),
                ) is None:
                    # The action callback writes its artifact before BaseAgent
                    # appends the tool result. A process killed in that window
                    # must fall back to an earlier, truly durable boundary.
                    continue
                candidates.append((
                    action.get("step", -1),
                    action.get("tool_index", -1),
                    action,
                ))
        if not candidates:
            return {}
        candidates.sort(key=lambda item: item[:2])
        action = candidates[-1][2]
        self.logger.warning(
            "Legacy result has no exact resume snapshot; truncating it to "
            "the most recent completed run_test."
        )
        step = action.get("step", -1)
        tool_index = action.get("tool_index", -1)
        code_patch = action.get("code_patch", "")
        test_patch = action.get("test_patch", "")
        test_file = self._test_file_through(step, tool_index)
        if test_file is None and action.get("is_reproduction_test_file") is True:
            test_file = (action.get("original_result") or {}).get("test_file")
        return {
            "code_patch": code_patch,
            "test_patch": test_patch,
            "test_file": test_file,
            "checkpoint_step": step,
            "checkpoint_tool_index": tool_index,
            "pending_guard_action": (
                action
                if self._guard_action_eligible(action)
                and (
                    "guard_result" not in action
                    or "code_check_result" not in action
                    or (
                        (
                            action.get("guard_successful") is False
                            or action.get("code_check_successful") is False
                        )
                        and action.get("guard_feedback_delivered") is not True
                    )
                )
                else None
            ),
            "guard_call_count": self._count_guard_calls_through(step, tool_index),
        }

    def _count_guard_calls_through(self, step: int, tool_index: int) -> int:
        boundary = (step, tool_index)
        count = 0
        for filename in os.listdir(self.action_storage_dir):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(self.action_storage_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as file:
                    action = json.load(file)
            except (OSError, ValueError):
                continue
            position = (action.get("step", -1), action.get("tool_index", -1))
            if position <= boundary and (
                    "guard_result" in action or "guard_error" in action
            ):
                count += 1
        return count

    def _test_file_through(self, step: int, tool_index: int) -> Optional[str]:
        test_file = None
        boundary = (step, tool_index)
        actions = []
        for filename in os.listdir(self.action_storage_dir):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(self.action_storage_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as file:
                    action = json.load(file)
            except (OSError, ValueError):
                continue
            position = (action.get("step", -1), action.get("tool_index", -1))
            if position <= boundary:
                actions.append((position, action))
        for _, action in sorted(actions, key=lambda item: item[0]):
            if action.get("succeed") is not True:
                continue
            args = action.get("args") or {}
            if action.get("action") == "create_test_file":
                test_file = args.get("path")
            elif action.get("action") == "move_test_file":
                test_file = args.get("new_path")
        return os.path.normpath(test_file) if test_file else None

    def _legacy_action_ran_reproduction_test(
            self,
            action: Dict[str, Any],
    ) -> bool:
        step = action.get("step", -1)
        tool_index = action.get("tool_index", -1)
        reproduction_test_file = self._test_file_through(step, tool_index)
        run_test_result = action.get("original_result") or {}
        if reproduction_test_file:
            return self._same_test_file(
                reproduction_test_file,
                run_test_result.get("test_file"),
            )
        # Compatibility for old logs whose create/move action artifacts are
        # unavailable but which recorded this classification directly.
        return action.get("is_reproduction_test_file") is True

    def _guard_action_eligible(self, action: Dict[str, Any]) -> bool:
        """Whether a completed run_test action satisfies the Guard contract."""
        original_result = action.get("original_result") or {}
        code_patch = action.get("code_patch")
        test_patch = action.get("test_patch")
        return bool(
            action.get("action") == run_test.TOOL_NAME
            and action.get("succeed") is True
            and self._legacy_action_ran_reproduction_test(action)
            and original_result.get("ret_code") == 0
            and isinstance(code_patch, str)
            and code_patch.strip()
            and isinstance(test_patch, str)
            and test_patch.strip()
        )

    def _remove_artifacts_after(self, step: int, tool_index: int) -> None:
        boundary = (step, tool_index)
        if not os.path.isdir(self.action_storage_dir):
            return
        for filename in os.listdir(self.action_storage_dir):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(self.action_storage_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as file:
                    artifact = json.load(file)
            except (OSError, ValueError):
                continue
            position = (
                artifact.get("step", -1),
                artifact.get("tool_index", -1),
            )
            is_boundary_run_test = (
                position == boundary
                and artifact.get("action") == "run_test"
            )
            if position > boundary or (
                    position == boundary and not is_boundary_run_test
            ):
                os.remove(path)

    #========== After tool call ==========#
    def _after_tool_message_appended(
            self,
            tool_name: str,
            tool_index: int,
            tool_call_id: str,
    ) -> None:
        # Persist only after the tool result has entered the conversation, so
        # load_messages can continue from the exact completed-tool boundary.
        self._save_resume_state()

    def append_user(self, user_prompt: str) -> None:
        super().append_user(user_prompt)
        # Guard feedback is appended by BaseAgent after the tool batch. Save a
        # matching snapshot so a resumed run does not lose that feedback.
        if hasattr(self, "resume_state_file"):
            self._save_resume_state()

    def _after_call_create_test_file(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-create_test_file"
        if succeed:
            self.code_patch = self.docker_container.extract_code_patch()
            self.test_patch = self.docker_container.extract_test_patch()
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "create_test_file",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
                "code_patch": self.code_patch,
                "test_patch": self.test_patch,
            }
        )
        self._save_resume_state()
        return "", succeed, original_result, str_result

    def _after_call_move_test_file(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-move_test_file"
        if succeed:
            self.code_patch = self.docker_container.extract_code_patch()
            self.test_patch = self.docker_container.extract_test_patch()
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "move_test_file",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
                "code_patch": self.code_patch,
                "test_patch": self.test_patch,
            }
        )
        self._save_resume_state()
        return "", succeed, original_result, str_result

    def _after_call_read_file(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-read_file"
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "read_file",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
            }
        )
        self._save_resume_state()
        return "", succeed, original_result, str_result

    def _after_call_str_replace(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-str_replace"
        if succeed:
            self.code_patch = self.docker_container.extract_code_patch()
            self.test_patch = self.docker_container.extract_test_patch()
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "str_replace",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
                "code_patch": self.code_patch,
                "test_patch": self.test_patch,
            }
        )
        self._save_resume_state()
        return "", succeed, original_result, str_result

    @staticmethod
    def _same_test_file(first: Optional[str], second: Optional[str]) -> bool:
        return bool(
            isinstance(first, str)
            and first
            and isinstance(second, str)
            and second
            and os.path.normpath(first) == os.path.normpath(second)
        )

    def _after_call_run_test(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-run_test"
        # Keep this classification for compatibility with legacy runs that can
        # only resume from a completed reproduction-test action.
        is_reproduction_test_file = bool(
            succeed
            and self._same_test_file(
                self.agent_resources.test_file,
                (original_result or {}).get("test_file"),
            )
        )
        self.code_patch = self.docker_container.extract_code_patch()
        self.test_patch = self.docker_container.extract_test_patch()

        action = {
            "step": self.step,
            "tool_index": tool_index,
            "action": "run_test",
            "succeed": succeed,
            "args": args,
            "original_result": original_result,
            "str_result": str_result,
            "code_patch": self.code_patch,
            "test_patch": self.test_patch,
            "is_reproduction_test_file": is_reproduction_test_file,
        }
        action_path = os.path.join(self.action_storage_dir, f"{key}.json")
        write_json(action_path, action)

        guard_prompt = ""
        guard_eligible = bool(
            self.guard is not None
            and self._guard_action_eligible(action)
        )
        if guard_eligible and self._guard_call_count < self.max_guard_calls:
            guard_prompt = self._run_guard_for_action(action, action_path)
        elif guard_eligible:
            action["guard_skipped"] = "max_guard_calls_reached"
            write_json(action_path, action)

        self._save_resume_state()
        return guard_prompt, succeed, original_result, str_result

    def _process_pending_guard(self) -> None:
        action = self._pending_guard_action
        if self.guard is None or not isinstance(action, dict):
            return
        if not self._guard_action_eligible(action):
            self.logger.warning(
                "Discarding pending Guard action that no longer satisfies "
                "the Guard trigger conditions."
            )
            self._pending_guard_action = None
            self._save_resume_state()
            return
        step = action.get("step")
        tool_index = action.get("tool_index")
        if not isinstance(step, int) or not isinstance(tool_index, int):
            self.logger.warning("Discarding malformed pending Guard action.")
            self._pending_guard_action = None
            self._save_resume_state()
            return

        action_path = os.path.join(
            self.action_storage_dir,
            f"[{step}]-{tool_index}-run_test.json",
        )
        needs_guard = (
            "guard_result" not in action
            or "code_check_result" not in action
        )
        if needs_guard and self._guard_call_count < self.max_guard_calls:
            guard_prompt = self._run_guard_for_action(action, action_path)
        elif needs_guard:
            action["guard_skipped"] = "max_guard_calls_reached"
            write_json(action_path, action)
            guard_prompt = ""
        else:
            guard_prompt = self._guard_feedback_prompt_for_action(action)
            if guard_prompt:
                action["guard_feedback_delivered"] = True
                write_json(action_path, action)
        self._pending_guard_action = None
        if guard_prompt:
            self.append_user(guard_prompt)
        else:
            self._save_resume_state()

    def _run_guard_for_action(self, action: Dict, action_path: str) -> str:
        original_result = action.get("original_result") or {}
        guard_prompt = ""
        self._guard_call_count += 1
        if "guard_result" not in action:
            try:
                guard_response = self.guard.check_level1(
                    test_file=original_result["test_file"],
                    code_patch=action.get("code_patch", ""),
                    test_patch=action.get("test_patch", ""),
                    step=action.get("step", self.step),
                )
                guard_result = guard_response.get("guard_result") or {}
                guard_successful = not (guard_result.get("reject", False) is True)
                action["guard_result"] = guard_result
                action["guard_successful"] = guard_successful
                action["guard_content"] = guard_response.get("guard_content", "")
            except Exception as error:
                action["guard_error"] = str(error)
                self.logger.exception(
                    "Guard reproduction check failed; continuing without "
                    "reproduction-test feedback."
                )

        if "code_check_result" not in action:
            try:
                check_response = self.guard.check_level2(
                    test_file=original_result["test_file"],
                    code_patch=action.get("code_patch", ""),
                    step=action.get("step", self.step),
                )
                check_result = check_response.get("guard_result") or {}
                check_successful = not (check_result.get("reject", False) is True)
                action["code_check_result"] = check_result
                action["code_check_successful"] = check_successful
                action["code_check_content"] = check_response.get(
                    "guard_content",
                    "",
                )
            except Exception as error:
                action["code_check_error"] = str(error)
                self.logger.exception(
                    "Guard code check failed; continuing without code-fix "
                    "feedback."
                )

        guard_prompt = self._guard_feedback_prompt_for_action(action)
        if guard_prompt:
            action["guard_feedback_delivered"] = True
        write_json(action_path, action)
        return guard_prompt

    @staticmethod
    def _guard_feedback_prompt_for_action(action: Dict[str, Any]) -> str:
        guard_content = ""
        check_content = ""
        if action.get("guard_successful") is False:
            guard_content = action.get("guard_content") or json.dumps(
                action.get("guard_result") or {},
                ensure_ascii=False,
            )
        if action.get("code_check_successful") is False:
            check_content = action.get("code_check_content") or json.dumps(
                action.get("code_check_result") or {},
                ensure_ascii=False,
            )
        if not guard_content and not check_content:
            return ""
        if guard_content and check_content:
            return RepoAgent._test_and_code_guard_feedback_prompt(
                guard_content=guard_content,
                check_content=check_content,
            )
        if guard_content:
            return RepoAgent._test_guard_feedback_prompt(guard_content)
        return RepoAgent._code_guard_feedback_prompt(check_content)

    @staticmethod
    def _test_guard_feedback_prompt(guard_content: str) -> str:
        return f"""\
The reviewer raised questions and modification suggestions about the current reproduction tests:

<REPRODUCTION_GUARD_CHECK>
{guard_content}
</REPRODUCTION_GUARD_CHECK>

Analyze the assessment results, then proceed as follows:

1. Based on the issue description, understand and analyze whether the reported feedback is sound. If the feedback is accurate, fix the problematic areas according to the suggested changes.
2. Rerun the updated reproduction tests and check whether any new issues arise, and whether they expose areas that were not fixed by the previous code fix.
3. If any new problems occur, analyze the root cause and fix them.
4. Once no new problems are found, run the relevant regression tests and continue with the rest of your plan.
"""

    @staticmethod
    def _code_guard_feedback_prompt(check_content: str) -> str:
        return f"""\
The reviewer raised questions and modification suggestions about the current code fix:

<CODE_FIX_GUARD_CHECK>
{check_content}
</CODE_FIX_GUARD_CHECK>

Analyze the guard's assessment carefully, then proceed as follows:

1. Based on the issue description, understand and analyze whether the feedback is sound. If the feedback is accurate, fix the problematic areas according to the suggested changes.
2. Rerun the reproduction tests and evaluate whether the updated solution actually resolves the issue.
3. If any new problems occur, analyze the root cause and fix them.
4. Once no new problems are found, run the relevant regression tests and continue with the rest of your plan.
"""

    @staticmethod
    def _test_and_code_guard_feedback_prompt(
            guard_content: str,
            check_content: str,
    ) -> str:
        return f"""\
The code and tests were checked independently, and both checks found some issues:

Below is the code-fix guard's assessment:

<CODE_FIX_GUARD_CHECK>
{check_content}
</CODE_FIX_GUARD_CHECK>

Below is the reproduction-test guard's assessment:

<REPRODUCTION_GUARD_CHECK>
{guard_content}
</REPRODUCTION_GUARD_CHECK>

Analyze both guard assessments carefully, then proceed as follows:

1. Based on the issue description, understand and analyze whether the feedback from both guards is sound. If the feedback is accurate, fix the problematic areas according to the suggested changes.
2. Rerun the reproduction tests and verify that both the code fix and the tests still pass, and that the updated implementation actually resolves the issue.
3. If any new problems are exposed, analyze the root cause and fix them.
4. Once no new problems are found, run the relevant regression tests and continue with the rest of your plan.
"""

    @staticmethod
    def _guard_feedback_prompt(guard_content: str) -> str:
        return RepoAgent._test_guard_feedback_prompt(guard_content)

    @staticmethod
    def _code_check_feedback_prompt(check_content: str) -> str:
        return RepoAgent._code_guard_feedback_prompt(check_content)

    def _after_call_finished(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-finished"
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "finished",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
            }
        )
        return "", succeed, original_result, str_result

    def _after_call_grep_search(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-grep_search"
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "grep_search",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
            }
        )
        return "", succeed, original_result, str_result

    def _after_call_glob_file(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-glob_file"
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "glob_file",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
            }
        )
        return "", succeed, original_result, str_result

    def _after_call_list_dir(self, tool_index: int, args: Dict, succeed: bool, original_result: Dict, str_result: str) -> Tuple[str, bool, Any, str]:
        key = f"[{self.step}]-{tool_index}-list_dir"
        write_json(
            os.path.join(self.action_storage_dir, f"{key}.json"),
            {
                "step": self.step,
                "tool_index": tool_index,
                "action": "list_dir",
                "succeed": succeed,
                "args": args,
                "original_result": original_result,
                "str_result": str_result,
            }
        )
        return "", succeed, original_result, str_result
