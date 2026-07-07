import difflib
import os
from typing import Any, Dict, Tuple, override

from utils.docker_container import DockerContainer
from . import create_test_file

from .repo_tool import RepoTool
from .tool_constants import AgentResources

TOOL_NAME = "str_replace"
PREVIEW_MAX_LINES = 100


class StrReplace(RepoTool):
    def __init__(
            self,
            docker_container: DockerContainer,
            agent_resources: AgentResources,
    ) -> None:
        self.agent_resources = agent_resources

        repo_root = docker_container.repo_root
        description = f"""\
Replace an exact string in an existing repository file.

This tool is only for modifying an existing, readable file. It **must not** be used to create a new file. 

Before calling this tool, the target file must be first located and read, then confirm both of the following:
1. The file exists and is readable.
2. `old_str` appears in that file exactly as provided.

Use this tool for small, deterministic edits when you already know the exact text to replace. 

Prefer the smallest unique replacement that expresses the intended change. 
Do not replace an entire function, class, or large block when a smaller statement, branch, parameter, import, or adjacent few lines can be replaced instead. 
Include only the necessary unchanged context to make `old_str` unique. 

The tool requires the old string to appear exactly once in the file. This helps avoid accidental edits. 

The match is exact, case-sensitive, and whitespace-sensitive. Do not call this tool with guessed text, approximate text, or text that has not been verified from the current file contents.

After a successful edit, the tool returns a small numbered preview of the changed lines, including nearby context.
"""
        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute file path to modify. "
                        f'The path must be an existing file under "{repo_root}", for example: "{repo_root}/src/main.py". Relative paths are not supported.'
                    )
                },
                "old_str": {
                    "type": "string",
                    "description": (
                        "Exact string to replace. Matching is case-sensitive and whitespace-sensitive. "
                        "Use the shortest unique snippet needed for the edit; avoid whole functions or large blocks."
                    )
                },
                "new_str": {
                    "type": "string",
                    "description": (
                        "Replacement string. Keep it scoped to the same minimal snippet as `old_str`. "
                        "It may be empty if you want to delete the matched text."
                    )
                }
            },
            "required": ["path", "old_str", "new_str"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
            self,
            path: str,
            old_str: str,
            new_str: str,
    ) -> Tuple[bool, Dict[str, Any], str]:
        if not (path or "").strip():
            output = "File updated failed: path cannot be empty."
            return False, {}, output

        normalized_path = self.resolve_repo_path(path)
        if normalized_path is None:
            output = "File updated failed: " + self.repo_path_error(path)
            return False, {}, output

        # File exists
        content = self.read_repo_file(normalized_path)
        if content is None:
            output = f"File updated failed: file does not exist: {normalized_path}"
            return False, {}, output

        # Not existing test file
        if self.is_test_file_path(normalized_path) and normalized_path not in self.agent_resources.get_created_files():
            output = (
                "File updated failed: cannot modify test files "
                f"matching test*.py or *test(s).py unless they were created by the `{create_test_file.TOOL_NAME}` tool: {normalized_path}"
            )
            return False, {}, output

        if old_str == "":
            output = "File updated failed: old_str cannot be empty."
            return False, {}, output

        match_count = content.count(old_str)

        if match_count == 0:
            output = "File updated failed: old_str was not found in the file."
            return False, {}, output

        if match_count != 1:
            output = (
                "File updated failed: "
                f"old_str matched {match_count} times in the file; "
                "expected exactly 1 match."
            )
            return False, {}, output

        old_str_start_index = content.index(old_str)
        old_str_end_index = old_str_start_index + len(old_str)
        updated_content = content.replace(old_str, new_str, 1)
        new_str_start_index = old_str_start_index
        new_str_end_index = new_str_start_index + len(new_str)

        if updated_content == content:
            output = "File updated failed: old_str is the same as new_str."
            return False, {}, output

        ok = self.docker_container.write_file_to_container(
            remote_path=normalized_path,
            content=updated_content,
        )
        if not ok:
            output = f"File updated failed: failed to write file: {normalized_path}"
            return False, {}, output

        preview = self._build_numbered_diff_preview(
            old_content=content,
            new_content=updated_content,
            path=normalized_path,
            max_lines=PREVIEW_MAX_LINES,
        )
        old_str_start_line, old_str_end_line = self._calculate_line_range(
            content=content,
            start_index=old_str_start_index,
            end_index=old_str_end_index,
        )
        new_str_start_line, new_str_end_line = self._calculate_line_range(
            content=updated_content,
            start_index=new_str_start_index,
            end_index=new_str_end_index,
        )
        old_str_lines = old_str_end_line - old_str_start_line + 1
        new_str_lines = new_str_end_line - new_str_start_line + 1

        message = (
            f"File updated successfully: {normalized_path}\n"
            "Replaced occurrences: 1\n\n"
            f"Preview:\n"
            f"{preview}"
        )
        return True, {
            "old_str_start_line": old_str_start_line,
            "old_str_end_line": old_str_end_line,
            "old_str_lines": old_str_lines,
            "new_str_start_line": new_str_start_line,
            "new_str_end_line": new_str_end_line,
            "new_str_lines": new_str_lines,
        }, message

    @staticmethod
    def _calculate_line_range(content: str, start_index: int, end_index: int) -> tuple[int, int]:
        start_line = content.count("\n", 0, start_index) + 1
        if end_index <= start_index:
            return start_line, start_line

        end_line = content.count("\n", 0, end_index - 1) + 1
        return start_line, end_line

    @staticmethod
    def _build_numbered_diff_preview(
            old_content: str,
            new_content: str,
            path: str,
            context_lines: int = 3,
            max_lines: int = 120,
    ) -> str:
        old_lines = old_content.splitlines()
        new_lines = new_content.splitlines()

        matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
        opcodes = matcher.get_opcodes()

        interesting_ranges: list[tuple[int, int, int, int]] = []
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                continue

            old_start = max(i1 - context_lines, 0)
            old_end = min(i2 + context_lines, len(old_lines))
            new_start = max(j1 - context_lines, 0)
            new_end = min(j2 + context_lines, len(new_lines))
            interesting_ranges.append((old_start, old_end, new_start, new_end))

        interesting_ranges = StrReplace._merge_ranges(interesting_ranges)

        if not interesting_ranges:
            return f"File: {path}\n(no visible diff)"

        output: list[str] = [f"File: {path}"]
        rendered_lines = 1

        for range_index, (old_start, old_end, new_start, new_end) in enumerate(interesting_ranges):
            if range_index > 0:
                output.append("...")
                rendered_lines += 1

            old_slice = old_lines[old_start:old_end]
            new_slice = new_lines[new_start:new_end]

            submatcher = difflib.SequenceMatcher(a=old_slice, b=new_slice)

            for tag, i1, i2, j1, j2 in submatcher.get_opcodes():
                if rendered_lines >= max_lines:
                    output.append("... preview truncated ...")
                    return "\n".join(output)

                if tag == "equal":
                    for idx in range(j1, j2):
                        line_no = new_start + idx + 1
                        output.append(f"{line_no}|  {new_lines[new_start + idx]}")
                        rendered_lines += 1

                        if rendered_lines >= max_lines:
                            output.append("... preview truncated ...")
                            return "\n".join(output)

                elif tag == "delete":
                    for idx in range(i1, i2):
                        line_no = old_start + idx + 1
                        output.append(f"{line_no}|- {old_lines[old_start + idx]}")
                        rendered_lines += 1

                        if rendered_lines >= max_lines:
                            output.append("... preview truncated ...")
                            return "\n".join(output)

                elif tag == "insert":
                    for idx in range(j1, j2):
                        line_no = new_start + idx + 1
                        output.append(f"{line_no}|+ {new_lines[new_start + idx]}")
                        rendered_lines += 1

                        if rendered_lines >= max_lines:
                            output.append("... preview truncated ...")
                            return "\n".join(output)

                elif tag == "replace":
                    for idx in range(i1, i2):
                        line_no = old_start + idx + 1
                        output.append(f"{line_no}|- {old_lines[old_start + idx]}")
                        rendered_lines += 1

                        if rendered_lines >= max_lines:
                            output.append("... preview truncated ...")
                            return "\n".join(output)

                    for idx in range(j1, j2):
                        line_no = new_start + idx + 1
                        output.append(f"{line_no}|+ {new_lines[new_start + idx]}")
                        rendered_lines += 1

                        if rendered_lines >= max_lines:
                            output.append("... preview truncated ...")
                            return "\n".join(output)

        return "\n".join(output)

    @staticmethod
    def _merge_ranges(ranges: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if not ranges:
            return []

        merged: list[tuple[int, int, int, int]] = []

        for old_start, old_end, new_start, new_end in ranges:
            if not merged:
                merged.append((old_start, old_end, new_start, new_end))
                continue

            last_old_start, last_old_end, last_new_start, last_new_end = merged[-1]

            old_ranges_overlap = old_start <= last_old_end
            new_ranges_overlap = new_start <= last_new_end

            if old_ranges_overlap and new_ranges_overlap:
                merged[-1] = (
                    last_old_start,
                    max(last_old_end, old_end),
                    last_new_start,
                    max(last_new_end, new_end),
                )
            else:
                merged.append((old_start, old_end, new_start, new_end))

        return merged

    @staticmethod
    def _resolve_allowed_path(repo_root: str, path: str) -> str | None:
        if not path:
            return None

        if not os.path.isabs(path):
            return None

        normalized = os.path.normpath(path)

        if normalized != repo_root and not normalized.startswith(repo_root + os.sep):
            return None

        return normalized
