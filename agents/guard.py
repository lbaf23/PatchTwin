from logging import Logger
from typing import List, Dict, Optional
from collections import defaultdict
import json
import os
import re

from agents.base_agent import BaseAgent
from tools import create_test_file, str_replace, read_file, move_test_file
from utils.docker_container import DockerContainer
from utils.format_utils import format_process_output
from utils.hash_utils import hash_string
from utils.litellm_api import LiteLLMAPI


MAX_READ_FILES = 1000


def format_guard_result(format_guard_result: Dict) -> str:
    result = ""
    for k in format_guard_result.keys():
        result += f"### {k}:\n{format_guard_result[k]}\n\n"
    return result.strip()


def extract_last_json_block(content: str) -> Dict:
    if not content:
        return {}

    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced_blocks):
        block = block.strip()
        if not block:
            continue
        try:
            data = json.loads(block)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    candidate = None
    for match in re.finditer(r"\{", content):
        try:
            data, end = decoder.raw_decode(content[match.start():])
            if isinstance(data, dict):
                candidate = data
        except json.JSONDecodeError:
            continue
    return candidate or {}


AGENT_NAME = "Guard"


class Guard(BaseAgent):
    def __init__(
            self,
            run_id: str,
            issue_description: str,
            api: LiteLLMAPI,
            docker_container: DockerContainer,
            result_dir: str,
            config: Dict,
            logger: Logger,
    ):
        self.result_dir = result_dir
        self.docker_container = docker_container
        self.api = api
        self.issue_description = issue_description
        self.actions_dir = os.path.join(result_dir, "actions")
        self.guard_dir = os.path.join(result_dir, "guard")
        os.makedirs(self.guard_dir, exist_ok=True)
        self.max_read_files = MAX_READ_FILES  # collect max last read file actions

        super().__init__(AGENT_NAME, run_id, api, None, result_dir, config, logger)

    def _guard_cache_key(self, s: List) -> str:
        return hash_string(json.dumps(
            s,
            sort_keys=True,
            ensure_ascii=False,
        ))

    def _guard_cache_path(self, step: int, cache_key: str) -> str:
        return os.path.join(self.guard_dir, f"[{step}]-{cache_key}.json")

    def _load_guard_cache(self, cache_key: str) -> Optional[Dict]:
        if not os.path.isdir(self.guard_dir):
            return None

        suffix = f"-{cache_key}.json"
        candidates = []
        for filename in os.listdir(self.guard_dir):
            if not filename.endswith(suffix):
                continue

            path = os.path.join(self.guard_dir, filename)
            try:
                candidates.append((os.path.getmtime(path), path))
            except OSError:
                continue

        for _, path in sorted(candidates, key=lambda item: item[0], reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cached_content = json.load(f)
            except Exception:
                if getattr(self, "logger", None):
                    self.logger.exception(f"Failed to read Guard cache: {path}")
                continue

            if isinstance(cached_content, dict) and "guard_result" in cached_content:
                guard_result = cached_content.get("guard_result", None)
                if getattr(self, "logger", None):
                    self.logger.info(f"Guard cache hit: {cache_key} {path}")

                return guard_result

        return None

    def _write_guard_cache(
            self,
            step: int,
            cache_key: str,
            guard_result: Dict,
    ) -> None:
        os.makedirs(self.guard_dir, exist_ok=True)
        cache_path = self._guard_cache_path(step, cache_key)
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "step": step,
                        "cache_key": cache_key,
                        "guard_result": guard_result,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception:
            if getattr(self, "logger", None):
                self.logger.exception(f"Failed to write Guard cache: {cache_path}")

    def check_level1(self, test_file: str, code_patch: str, test_patch: str, step: int = 0) -> Dict:
        original_repo_context = self.extract_original_read_file_context(exclude_files=[test_file])

        # Load cache result
        key_list = [test_file, test_patch, original_repo_context]
        cache_key = self._guard_cache_key(key_list)
        cached_result = self._load_guard_cache(cache_key)
        if cached_result is not None:
            return cached_result

        # Run the reproduction test against the original code while preserving
        # the coding agent's current patch exactly.
        clean_code, _, clean_stderr = self.docker_container.clean_patch(code_patch)
        if clean_code != 0:
            # clean_patch may have applied part of its operation before
            # failing. Best-effort restoration keeps the Guard fail-open path
            # from silently changing the coding agent's repository state.
            self.docker_container.restore_patch(code_patch)
            raise RuntimeError(
                "Guard could not temporarily remove the code patch: "
                f"{clean_stderr.strip()}"
            )
        try:
            test_target = self.docker_container.repo_relative_path(test_file)
            before_run_res = self.docker_container.run_test_files(
                test_files=[test_target],
                mode="mini"
            )
        finally:
            restore_code, _, restore_stderr = self.docker_container.restore_patch(
                code_patch
            )
            if restore_code != 0:
                raise RuntimeError(
                    "Guard could not restore the code patch: "
                    f"{restore_stderr.strip()}"
                )
        before_output = format_process_output(*before_run_res)
        system_prompt = """\
<ROLE>
You are a professional software review expert.
</ROLE>

<TASK>
Analyze whether the proposed reproduction test successfully reproduces the reported issue and can validate a correct code fix, and decide whether to reject this test as the final standard for validating the code fix.

### Inputs:
- the issue description, which is the source of truth;
- relevant context from the original repository;
- the proposed reproduction test patch;
- the result of running that test against the original repository.

### Requirements:
- Use the issue description as the sole correctness specification.
- Do not introduce broader requirements that are absent from the issue. Anything not explicitly stated or necessarily implied by the issue is outside the scope of the reproduction test.
- Clearly distinguish between:
    - reproduction: whether the proposed test fails on the original repository and can pass after a correct fix for the issue is applied;
    - alignment: whether the test assertions and expected behavior are behaviorally consistent with the issue.
- Do not treat a failing test as a successful reproduction if the failure is caused by unrelated factors, such as import errors.
- The test does not need to be textually identical to the issue's triggering script; what matters is behavioral consistency.
- The coding agent is only allowed to modify this single test file or move the file. It is not allowed to create or delete files. Therefore, any modification suggestions must be limited to editing the contents of the test file or moving the file, and must not suggest creating or deleting files.

### Workflow:
1. Check whether the test fails when run against the original repository. Then determine whether the failure is related to the issue, and analyze whether the test can pass after a correct code fix is applied.
2. Analyze the current test assertions and expected results, and determine whether their expected behavior satisfies the requirements described in the issue. Identify any misunderstandings between the test expectations and the behavior requested by the issue.
3. Set `reject` to `false` only if all of the following conditions are met:
    - the test successfully reproduces the reported issue on the original repository;
    - the expected behavior asserted by the test is aligned with the issue requirements.
    Otherwise, set `reject` to `true`.
4. If the test should be rejected, provide concrete modification suggestions for the coding agent. Suggestions should focus only on changes needed to make the reproduction test accurately reproduce, and align with the reported issue. If the test passes all checks, use an empty string for `next_actions`.
5. First, write your reasoning process. Then provide your final answer in a markdown JSON block wrapped in triple backticks, for example:

```json
{
    "reproduction_check": "Analysis of whether the issue was successfully reproduced.",
    "alignment_check": "Analysis of whether the expected behavior asserted by the current test is aligned with the issue requirements.",
    "reject": true | false,
    "next_actions": "Concrete modification suggestions limited to editing the contents of the test file or moving the test file. Do not suggest creating or deleting files. Use an empty string if no changes are needed."
}
```
</TASK>
"""
        user_prompt = f"""\
<ISSUE_DESCRIPTION>
{self.issue_description}
</ISSUE_DESCRIPTION>

<REPO_CONTEXT>
{original_repo_context}
</REPO_CONTEXT>

<REPRODUCTION_TEST>
{test_patch}
</REPRODUCTION_TEST>

<RUN_RESULTS_ON_ORIGINAL_REPO>
{before_output}
</RUN_RESULTS_ON_ORIGINAL_REPO>
"""
        self.set_system(system_prompt)
        self.append_user(user_prompt)
        res = self._call()
        content = res["content"]
        guard_result = extract_last_json_block(content)
        guard_result["test_run_result_on_original_repo"] = before_output
        guard_content = format_guard_result(guard_result)
        result = {
            "guard_result": guard_result,
            "guard_content": guard_content,
        }
        self._write_guard_cache(step, cache_key, result)
        return result

    def check_level2(
            self,
            test_file: str,
            code_patch: str,
            step: int = 0,
            **_: Dict,
    ) -> Dict:
        original_repo_context = self.extract_original_read_file_context(exclude_files=[test_file])
        key_list = ["code_fix_check", original_repo_context, code_patch]

        cache_key = self._guard_cache_key(key_list)
        cached_result = self._load_guard_cache(cache_key)
        if cached_result is not None:
            return cached_result

        system_prompt = """\
<ROLE>
You are a professional software review expert.
</ROLE>

<TASK>
Analyze whether the proposed code fix successfully and completely resolves the issue, and decide whether the code fix should be rejected as the final solution.

### Inputs:
- the issue description, which is the source of truth;
- relevant context from the original repository;
- the code fix patch.

### Requirements:
- Use the issue description as the only correctness specification.
- Do not introduce broader requirements that are not stated or necessarily implied by the issue.
- Anything not explicitly stated or necessarily implied by the issue is outside the scope of the review.
- Focus only on whether the submitted patch resolves the issue, not on unrelated code quality, style, refactoring opportunities, or potential improvements.
- Clearly distinguish whether the fix successfully and completely resolves all problems covered by the issue.

### Workflow:
1. Compare the code fix against the issue description.
2. Determine whether the code fix successfully resolves every problem mentioned or necessarily implied by the issue.
3. Set `reject` to `false` only if the code fix successfully and completely resolves the issue. Otherwise, set `reject` to `true`.
4. If the code fix should be rejected, provide concrete and actionable modification suggestions for the coding agent.
5. First, write your reasoning process. Then provide your final answer in a markdown JSON block wrapped in triple backticks, for example:

```json
{
    "fix_check": "Analyze whether the code fix successfully and completely resolves the issue.",
    "reject": true | false,
    "next_actions": "Concrete modification suggestions for the code fix. Leave this empty if the fix passes the review."
}
```
</TASK>
"""
        user_prompt = f"""\
<ISSUE_DESCRIPTION>
{self.issue_description}
</ISSUE_DESCRIPTION>

<REPO_CONTEXT>
{original_repo_context}
</REPO_CONTEXT>

<CODE_FIX>
{code_patch}
</CODE_FIX>
"""

        self.set_system(system_prompt)
        self.append_user(user_prompt)
        res = self._call()
        content = res["content"]
        check_result = extract_last_json_block(content)
        check_content = format_guard_result(check_result)
        result = {
            "guard_result": check_result,
            "guard_content": check_content,
        }
        self._write_guard_cache(step, cache_key, result)
        return result

    def extract_file_context(self, exclude_files: List[str] = None) -> str:
        """
        Extract file context from action logs.

        Args:
            exclude_files: Repository-relative or container paths to omit from
                the extracted context. If an excluded file is later moved by a
                move_test_file action, its final destination is also omitted.

        Semantics:
        - Diff section is the real diff between the initial repository state
          and the current docker container state.
        - Previously read ranges are mapped exactly to the current file state
          by replaying later str_replace metadata and move_test_file actions.
        - create_test_file and move_test_file-created destinations are treated
          as created files relative to HEAD.
        - succeed=false actions are ignored.
        - This function must not mutate the repo working tree or index.

        Supported actions:
        - read_file
        - str_replace
        - create_test_file
        - move_test_file
        """

        import difflib

        READ_FILE = read_file.TOOL_NAME
        STR_REPLACE = str_replace.TOOL_NAME
        CREATE_TEST_FILE = create_test_file.TOOL_NAME
        MOVE_TEST_FILE = move_test_file.TOOL_NAME

        def _action_sort_key(filename: str):
            m = re.match(r"^\[(\d+)\]-(\d+)-(.+)\.json$", filename)
            if not m:
                return (10 ** 18, 10 ** 18, filename)
            return (int(m.group(1)), int(m.group(2)), filename)

        def _load_actions() -> List[Dict]:
            if not os.path.isdir(self.actions_dir):
                return []

            actions = []
            for filename in sorted(os.listdir(self.actions_dir), key=_action_sort_key):
                if not filename.endswith(".json"):
                    continue

                path = os.path.join(self.actions_dir, filename)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        action = json.load(f)
                    action["_action_file"] = filename
                    actions.append(action)
                except Exception as e:
                    if getattr(self, "logger", None):
                        self.logger.warning(f"Failed to load action file {path}: {e}")

            return actions

        def _split_lines(content: str) -> List[str]:
            if content is None:
                return []
            return content.splitlines()

        def _normalize_path(path: str) -> str:
            return os.path.normpath(path) if path else path

        def _path_candidates(path: str) -> set:
            candidates = set()
            normalized = _normalize_path(path)

            if normalized:
                candidates.add(normalized)

                if hasattr(self.docker_container, "repo_relative_path"):
                    repo_relative = self.docker_container.repo_relative_path(normalized)
                    if repo_relative:
                        candidates.add(_normalize_path(repo_relative))

            return candidates

        def _is_excluded_path(path: str, excluded_paths: set) -> bool:
            return bool(_path_candidates(path) & excluded_paths)

        def _fmt_normal(line_no: int, line: str) -> str:
            return f"{line_no}|{line}"

        def _fmt_removed(line_no: int, line: str) -> str:
            return f"{line_no}|-{line}"

        def _fmt_added(line_no: int, line: str) -> str:
            return f"{line_no}|+{line}"

        def _repo_state_signature():
            if hasattr(self.docker_container, "repo_state_signature"):
                return self.docker_container.repo_state_signature()
            return None

        def _read_final_lines(path: str) -> List[str]:
            content = self.docker_container.read_file_from_container(path)
            return _split_lines(content)

        def _read_initial_lines(path: str) -> List[str]:
            if not hasattr(self.docker_container, "read_file_from_git_head"):
                return []

            exists, content = self.docker_container.read_file_from_git_head(path)
            if not exists:
                return []

            return _split_lines(content)

        def _read_file_actual_range(action: Dict) -> tuple:
            """
            Return the historical read_file range.

            read_file rule:
            - if start_line and end_line are both absent: 1-200
            - if end_line is absent: start_line-(start_line+199)
            - otherwise: start_line-end_line

            If original_result contains numbered lines, use the actual returned
            first/last line because EOF may make it shorter than requested.
            """
            original_result = action.get("original_result", "")
            numbered = []

            if isinstance(original_result, str):
                for line in original_result.splitlines():
                    m = re.match(r"^(\d+)\|", line)
                    if m:
                        numbered.append(int(m.group(1)))

            if numbered:
                return min(numbered), max(numbered)

            args = action.get("args") or {}
            start = args.get("start_line")
            end = args.get("end_line")

            if start is None:
                start = 1
            if end is None:
                end = int(start) + 199

            return int(start), int(end)

        def _get_replace_old_range(action: Dict):
            result = action.get("original_result") or {}
            old_start = result.get("old_str_start_line")
            old_end = result.get("old_str_end_line")

            if old_start is not None and old_end is not None:
                return int(old_start), int(old_end)

            args = action.get("args") or {}
            old_lines = _split_lines(args.get("old_str", ""))

            if old_start is not None:
                old_start = int(old_start)
                return old_start, old_start + len(old_lines) - 1

            return None

        def _get_replace_new_range(action: Dict):
            result = action.get("original_result") or {}
            new_start = result.get("new_str_start_line")
            new_end = result.get("new_str_end_line")

            if new_start is not None and new_end is not None:
                return int(new_start), int(new_end)

            args = action.get("args") or {}
            new_lines = _split_lines(args.get("new_str", ""))

            if new_start is not None and len(new_lines) > 0:
                new_start = int(new_start)
                return new_start, new_start + len(new_lines) - 1

            return None

        def _replace_delta(action: Dict) -> int:
            args = action.get("args") or {}
            old_lines = _split_lines(args.get("old_str", ""))
            new_lines = _split_lines(args.get("new_str", ""))

            result = action.get("original_result") or {}
            old_lines_count = result.get("old_str_lines")
            new_lines_count = result.get("new_str_lines")

            if old_lines_count is None:
                old_lines_count = len(old_lines)
            if new_lines_count is None:
                new_lines_count = len(new_lines)

            return int(new_lines_count) - int(old_lines_count)

        def _transform_range_by_replace(start: int, end: int, action: Dict):
            """
            Map [start, end] from the coordinate system before `action` to the
            coordinate system after `action`.
            """
            old_range = _get_replace_old_range(action)
            if old_range is None:
                return None

            old_start, old_end = old_range
            delta = _replace_delta(action)

            if end < old_start:
                return start, end

            if start > old_end:
                return start + delta, end + delta

            new_range = _get_replace_new_range(action)
            if new_range is not None:
                new_start, new_end = new_range
            else:
                new_start = old_start
                new_end = old_start

            mapped_start = start if start < old_start else new_start

            if end > old_end:
                mapped_end = end + delta
            else:
                mapped_end = new_end

            if mapped_end < mapped_start:
                mapped_end = mapped_start

            return mapped_start, mapped_end

        def _map_range_forward(path: str, start: int, end: int, actions_after: List[Dict]):
            cur_path = _normalize_path(path)
            cur_start, cur_end = int(start), int(end)

            for action in actions_after:
                if not action.get("succeed", False):
                    continue

                action_name = action.get("action")
                args = action.get("args") or {}

                if action_name == MOVE_TEST_FILE:
                    old_path = _normalize_path(args.get("old_path"))
                    new_path = _normalize_path(args.get("new_path"))

                    if old_path and new_path and old_path == cur_path:
                        cur_path = new_path

                    continue

                if action_name == STR_REPLACE:
                    action_path = _normalize_path(args.get("path"))
                    if action_path != cur_path:
                        continue

                    mapped = _transform_range_by_replace(cur_start, cur_end, action)
                    if mapped is not None:
                        cur_start, cur_end = mapped

                    continue

                if action_name == CREATE_TEST_FILE:
                    action_path = _normalize_path(args.get("path"))
                    if action_path == cur_path:
                        cur_start, cur_end = 1, 10 ** 18

            return cur_path, cur_start, cur_end

        def _follow_path(path: str, move_map: Dict[str, str]) -> str:
            path = _normalize_path(path)
            seen = set()

            while path in move_map and path not in seen:
                seen.add(path)
                path = move_map[path]

            return path

        def _merge_ranges(ranges: List[tuple], max_line: int) -> List[tuple]:
            cleaned = []

            for start, end in ranges:
                start = max(1, int(start))
                end = min(max_line, int(end))

                if start <= end:
                    cleaned.append((start, end))

            if not cleaned:
                return []

            cleaned.sort()
            merged = [cleaned[0]]

            for start, end in cleaned[1:]:
                prev_start, prev_end = merged[-1]

                if start <= prev_end + 3:
                    merged[-1] = (prev_start, max(prev_end, end))
                else:
                    merged.append((start, end))

            return merged

        def _build_diff_overlay(old_lines: List[str], new_lines: List[str], context: int = 3):
            max_line = len(new_lines)

            if old_lines == new_lines:
                return [], set(), defaultdict(list), []

            matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
            diff_ranges = []
            added_lines = set()
            removed_before = defaultdict(list)
            removed_at_eof = []

            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    continue

                if max_line > 0:
                    anchor_start = j1 + 1
                    anchor_end = max(j1 + 1, j2)

                    diff_ranges.append((
                        max(1, anchor_start - context),
                        min(max_line, anchor_end + context),
                    ))

                if tag in ("insert", "replace"):
                    for j in range(j1, j2):
                        added_lines.add(j + 1)

                if tag in ("delete", "replace"):
                    removed = [(i + 1, old_lines[i]) for i in range(i1, i2)]

                    if j1 < max_line:
                        removed_before[j1 + 1].extend(removed)
                    else:
                        removed_at_eof.extend(removed)

            return diff_ranges, added_lines, removed_before, removed_at_eof

        def _omit_marker(line_count: int) -> str:
            return f"(-- omit {line_count} lines --)"

        def _build_fused_context_lines(
                old_lines: List[str],
                final_lines: List[str],
                read_ranges: List[tuple],
                diff_context: int = 3,
        ) -> List[str]:
            max_line = len(final_lines)
            diff_ranges, added_lines, removed_before, removed_at_eof = _build_diff_overlay(
                old_lines,
                final_lines,
                context=diff_context,
            )

            merged = _merge_ranges(list(read_ranges) + diff_ranges, max_line)
            output = []

            for range_idx, (start, end) in enumerate(merged):
                if range_idx == 0:
                    omitted_before = start - 1
                else:
                    omitted_before = start - merged[range_idx - 1][1] - 1

                if omitted_before > 0:
                    output.append(_omit_marker(omitted_before))

                output.append("```python")

                for line_no in range(start, end + 1):
                    for old_line_no, old_line in removed_before.pop(line_no, []):
                        output.append(_fmt_removed(old_line_no, old_line))

                    if 1 <= line_no <= max_line:
                        line = final_lines[line_no - 1]

                        if line_no in added_lines:
                            output.append(_fmt_added(line_no, line))
                        else:
                            output.append(_fmt_normal(line_no, line))

                if removed_at_eof and end == max_line:
                    for old_line_no, old_line in removed_at_eof:
                        output.append(_fmt_removed(old_line_no, old_line))
                    removed_at_eof.clear()

                output.append("```")

            if merged:
                omitted_after = max_line - merged[-1][1]
                if omitted_after > 0:
                    output.append(_omit_marker(omitted_after))

            return output

        before_state = _repo_state_signature()

        try:
            exclude_path_set = set()
            for path in exclude_files or []:
                exclude_path_set.update(_path_candidates(path))

            actions = _load_actions()
            actions = [a for a in actions if a.get("succeed", False)]

            if not actions:
                return ""

            read_actions = []
            touched_paths = set()
            created_paths = set()
            first_seen = {}

            move_map = {}
            moved_from = {}

            for idx, action in enumerate(actions):
                action_name = action.get("action")
                args = action.get("args") or {}

                if action_name == MOVE_TEST_FILE:
                    old_path = _normalize_path(args.get("old_path"))
                    new_path = _normalize_path(args.get("new_path"))

                    if not old_path or not new_path:
                        continue

                    first_seen.setdefault(old_path, idx)
                    first_seen.setdefault(new_path, idx)

                    move_map[old_path] = new_path
                    moved_from[new_path] = old_path

                    touched_paths.add(old_path)
                    touched_paths.add(new_path)
                    continue

                path = _normalize_path(args.get("path"))

                if not path:
                    continue

                first_seen.setdefault(path, idx)

                if action_name == READ_FILE:
                    read_actions.append((idx, action))
                elif action_name == CREATE_TEST_FILE:
                    created_paths.add(path)
                    touched_paths.add(path)
                elif action_name == STR_REPLACE:
                    touched_paths.add(path)

            final_created_paths = set()

            for path in created_paths:
                final_created_paths.add(_follow_path(path, move_map))

            for new_path in moved_from:
                final_created_paths.add(new_path)

            recent_read_paths = []
            seen_read_paths = set()

            for _, read_action in reversed(read_actions):
                read_path = _normalize_path((read_action.get("args") or {}).get("path"))
                final_path = _follow_path(read_path, move_map)

                if not final_path or final_path in seen_read_paths:
                    continue

                seen_read_paths.add(final_path)
                recent_read_paths.append(final_path)

                if len(recent_read_paths) >= self.max_read_files:
                    break

            recent_read_paths.reverse()

            final_touched_paths = {
                _follow_path(path, move_map)
                for path in touched_paths
                if path
            }

            selected_paths = set(recent_read_paths) | final_touched_paths

            final_exclude_path_set = set(exclude_path_set)
            final_exclude_path_set.update(
                _follow_path(path, move_map)
                for path in exclude_path_set
                if path
            )

            selected_paths = {
                path for path in selected_paths
                if not _is_excluded_path(path, final_exclude_path_set)
            }

            ordered_paths = sorted(
                selected_paths,
                key=lambda p: first_seen.get(
                    moved_from.get(p, p),
                    first_seen.get(p, 10 ** 18),
                ),
            )

            read_ranges_by_final_path = defaultdict(list)

            for read_idx, read_action in read_actions:
                args = read_action.get("args") or {}
                read_path = _normalize_path(args.get("path"))

                if not read_path:
                    continue

                start, end = _read_file_actual_range(read_action)

                final_path, final_start, final_end = _map_range_forward(
                    read_path,
                    start,
                    end,
                    actions[read_idx + 1:],
                )

                if _is_excluded_path(final_path, final_exclude_path_set):
                    continue

                read_ranges_by_final_path[final_path].append((final_start, final_end))

            output_blocks = []

            for final_path in ordered_paths:
                final_lines = _read_final_lines(final_path)
                is_created = final_path in final_created_paths

                if is_created:
                    initial_lines = []
                else:
                    initial_lines = _read_initial_lines(final_path)

                context_lines = _build_fused_context_lines(
                    initial_lines,
                    final_lines,
                    read_ranges_by_final_path.get(final_path, []),
                    diff_context=3,
                )

                if not context_lines:
                    continue

                header = f"### File: {final_path}"

                if is_created:
                    old_path = moved_from.get(final_path)

                    if old_path and old_path != final_path:
                        header += f" (created, moved from {old_path})"
                    else:
                        header += " (created)"

                block = [header]
                block.extend(context_lines)

                output_blocks.append("\n".join(block))

            return "\n\n".join(output_blocks)

        finally:
            after_state = _repo_state_signature()

            if before_state is not None and after_state is not None:
                before_ret, before_stdout, before_stderr = before_state
                after_ret, after_stdout, after_stderr = after_state

                if before_ret == 0 and after_ret == 0 and before_stdout != after_stdout:
                    if getattr(self, "logger", None):
                        self.logger.error(
                            "Guard extract_file_context changed repo state. "
                            "This should never happen."
                        )

    def extract_original_read_file_context(self, exclude_files: List[str] = None) -> str:
        """
        Extract every successful read_file range as it would appear in the
        original repository state (HEAD), without showing diff markers.

        Args:
            exclude_files: Repository-relative or container paths to omit from
                the extracted context. If an excluded file was reached via a
                move_test_file action, both the source and destination names are
                treated as excluded.

        Semantics:
        - Each read_file range is mapped backward from the file state at the
          time of that read to the original repository state by reversing prior
          str_replace and move_test_file actions.
        - Files created by create_test_file before they were read are skipped,
          because they have no corresponding content in HEAD.
        - succeed=false actions are ignored.
        - This function does not read the current working tree and must not
          mutate the repo working tree or index.
        """

        READ_FILE = read_file.TOOL_NAME
        STR_REPLACE = str_replace.TOOL_NAME
        CREATE_TEST_FILE = create_test_file.TOOL_NAME
        MOVE_TEST_FILE = move_test_file.TOOL_NAME

        def _action_sort_key(filename: str):
            m = re.match(r"^\[(\d+)\]-(\d+)-(.+)\.json$", filename)
            if not m:
                return (10 ** 18, 10 ** 18, filename)
            return (int(m.group(1)), int(m.group(2)), filename)

        def _load_actions() -> List[Dict]:
            if not os.path.isdir(self.actions_dir):
                return []

            actions = []
            for filename in sorted(os.listdir(self.actions_dir), key=_action_sort_key):
                if not filename.endswith(".json"):
                    continue

                path = os.path.join(self.actions_dir, filename)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        action = json.load(f)
                    action["_action_file"] = filename
                    actions.append(action)
                except Exception as e:
                    if getattr(self, "logger", None):
                        self.logger.warning(f"Failed to load action file {path}: {e}")

            return actions

        def _split_lines(content: str) -> List[str]:
            if content is None:
                return []
            return content.splitlines()

        def _normalize_path(path: str) -> str:
            return os.path.normpath(path) if path else path

        def _path_candidates(path: str) -> set:
            candidates = set()
            normalized = _normalize_path(path)

            if normalized:
                candidates.add(normalized)

                if hasattr(self.docker_container, "repo_relative_path"):
                    repo_relative = self.docker_container.repo_relative_path(normalized)
                    if repo_relative:
                        candidates.add(_normalize_path(repo_relative))

            return candidates

        def _is_excluded_path(path: str, excluded_paths: set) -> bool:
            return bool(_path_candidates(path) & excluded_paths)

        def _fmt_normal(line_no: int, line: str) -> str:
            return f"{line_no}|{line}"

        def _repo_state_signature():
            if hasattr(self.docker_container, "repo_state_signature"):
                return self.docker_container.repo_state_signature()
            return None

        def _read_initial_lines(path: str) -> List[str]:
            if not hasattr(self.docker_container, "read_file_from_git_head"):
                return []

            exists, content = self.docker_container.read_file_from_git_head(path)
            if not exists:
                return []

            return _split_lines(content)

        def _read_file_actual_range(action: Dict) -> tuple:
            original_result = action.get("original_result", "")
            numbered = []

            if isinstance(original_result, str):
                for line in original_result.splitlines():
                    m = re.match(r"^(\d+)\|", line)
                    if m:
                        numbered.append(int(m.group(1)))

            if numbered:
                return min(numbered), max(numbered)

            args = action.get("args") or {}
            start = args.get("start_line")
            end = args.get("end_line")

            if start is None:
                start = 1
            if end is None:
                end = int(start) + 199

            return int(start), int(end)

        def _get_replace_old_range(action: Dict):
            result = action.get("original_result") or {}
            old_start = result.get("old_str_start_line")
            old_end = result.get("old_str_end_line")

            if old_start is not None and old_end is not None:
                return int(old_start), int(old_end)

            args = action.get("args") or {}
            old_lines = _split_lines(args.get("old_str", ""))

            if old_start is not None:
                old_start = int(old_start)
                return old_start, old_start + len(old_lines) - 1

            return None

        def _get_replace_new_range(action: Dict):
            result = action.get("original_result") or {}
            new_start = result.get("new_str_start_line")
            new_end = result.get("new_str_end_line")

            if new_start is not None and new_end is not None:
                return int(new_start), int(new_end)

            args = action.get("args") or {}
            new_lines = _split_lines(args.get("new_str", ""))

            if new_start is not None and len(new_lines) > 0:
                new_start = int(new_start)
                return new_start, new_start + len(new_lines) - 1

            return None

        def _replace_delta(action: Dict) -> int:
            args = action.get("args") or {}
            old_lines = _split_lines(args.get("old_str", ""))
            new_lines = _split_lines(args.get("new_str", ""))

            result = action.get("original_result") or {}
            old_lines_count = result.get("old_str_lines")
            new_lines_count = result.get("new_str_lines")

            if old_lines_count is None:
                old_lines_count = len(old_lines)
            if new_lines_count is None:
                new_lines_count = len(new_lines)

            return int(new_lines_count) - int(old_lines_count)

        def _transform_range_by_replace_backward(start: int, end: int, action: Dict):
            """
            Map [start, end] from the coordinate system after `action` back to
            the coordinate system before `action`.
            """
            old_range = _get_replace_old_range(action)
            if old_range is None:
                return None

            old_start, old_end = old_range
            new_range = _get_replace_new_range(action)

            if new_range is not None:
                new_start, new_end = new_range
            else:
                new_start = old_start
                new_end = old_start

            delta = _replace_delta(action)

            if end < new_start:
                return start, end

            if start > new_end:
                return start - delta, end - delta

            mapped_start = start if start < new_start else old_start

            if end > new_end:
                mapped_end = end - delta
            else:
                mapped_end = old_end

            if mapped_end < mapped_start:
                mapped_end = mapped_start

            return mapped_start, mapped_end

        def _map_range_backward_to_head(path: str, start: int, end: int, actions_before: List[Dict]):
            """
            Map a read_file range from the state at read time back to HEAD.

            Return:
                original_path, original_start, original_end

            Return None when the read range belongs to a file that did not exist
            in the original repository state.
            """
            cur_path = _normalize_path(path)
            cur_start, cur_end = int(start), int(end)

            for action in reversed(actions_before):
                if not action.get("succeed", False):
                    continue

                action_name = action.get("action")
                args = action.get("args") or {}

                if action_name == MOVE_TEST_FILE:
                    old_path = _normalize_path(args.get("old_path"))
                    new_path = _normalize_path(args.get("new_path"))

                    if old_path and new_path and new_path == cur_path:
                        cur_path = old_path

                    continue

                if action_name == STR_REPLACE:
                    action_path = _normalize_path(args.get("path"))

                    if action_path != cur_path:
                        continue

                    mapped = _transform_range_by_replace_backward(cur_start, cur_end, action)

                    if mapped is not None:
                        cur_start, cur_end = mapped

                    continue

                if action_name == CREATE_TEST_FILE:
                    action_path = _normalize_path(args.get("path"))

                    if action_path == cur_path:
                        return None

            return cur_path, cur_start, cur_end

        def _merge_ranges(ranges: List[tuple], max_line: int) -> List[tuple]:
            cleaned = []

            for start, end in ranges:
                start = max(1, int(start))
                end = min(max_line, int(end))

                if start <= end:
                    cleaned.append((start, end))

            if not cleaned:
                return []

            cleaned.sort()
            merged = [cleaned[0]]

            for start, end in cleaned[1:]:
                prev_start, prev_end = merged[-1]

                if start <= prev_end + 3:
                    merged[-1] = (prev_start, max(prev_end, end))
                else:
                    merged.append((start, end))

            return merged

        excluded_paths = set()
        for path in exclude_files or []:
            excluded_paths.update(_path_candidates(path))

        before_state = _repo_state_signature()

        try:
            actions = _load_actions()
            actions = [a for a in actions if a.get("succeed", False)]

            if not actions:
                return ""

            read_ranges_by_original_path = defaultdict(list)
            first_seen = {}

            for read_idx, action in enumerate(actions):
                if action.get("action") != READ_FILE:
                    continue

                args = action.get("args") or {}
                read_path = _normalize_path(args.get("path"))

                if not read_path:
                    continue

                if _is_excluded_path(read_path, excluded_paths):
                    continue

                start, end = _read_file_actual_range(action)

                mapped = _map_range_backward_to_head(
                    read_path,
                    start,
                    end,
                    actions[:read_idx],
                )

                if mapped is None:
                    continue

                original_path, original_start, original_end = mapped

                if _is_excluded_path(original_path, excluded_paths):
                    continue

                first_seen.setdefault(original_path, read_idx)
                read_ranges_by_original_path[original_path].append((original_start, original_end))

            output_blocks = []

            for original_path in sorted(
                    read_ranges_by_original_path,
                    key=lambda p: first_seen.get(p, 10 ** 18),
            ):
                original_lines = _read_initial_lines(original_path)

                if not original_lines:
                    continue

                ranges = _merge_ranges(
                    read_ranges_by_original_path[original_path],
                    len(original_lines),
                )

                if not ranges:
                    continue

                block = [f"### File: {original_path}"]

                for range_idx, (start, end) in enumerate(ranges):
                    if range_idx == 0:
                        omitted_before = start - 1
                    else:
                        omitted_before = start - ranges[range_idx - 1][1] - 1

                    if omitted_before > 0:
                        block.append(f"(-- omit {omitted_before} lines --)")

                    block.append("```python")

                    for line_no in range(start, end + 1):
                        block.append(_fmt_normal(line_no, original_lines[line_no - 1]))

                    block.append("```")

                omitted_after = len(original_lines) - ranges[-1][1]
                if omitted_after > 0:
                    block.append(f"(-- omit {omitted_after} lines --)")

                output_blocks.append("\n".join(block))

            return "\n\n".join(output_blocks)

        finally:
            after_state = _repo_state_signature()

            if before_state is not None and after_state is not None:
                before_ret, before_stdout, before_stderr = before_state
                after_ret, after_stdout, after_stderr = after_state

                if before_ret == 0 and after_ret == 0 and before_stdout != after_stdout:
                    if getattr(self, "logger", None):
                        self.logger.error(
                            "Guard extract_original_read_file_context changed repo state. "
                            "This should never happen."
                        )
