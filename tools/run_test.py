import os
from typing import Dict, List, override, Tuple

from utils.docker_container import DockerContainer, get_mini_test_cmd, get_mini_display_test_cmd
from utils.format_utils import format_process_output

from .repo_tool import RepoTool


TOOL_NAME = "run_test"
MAX_OUTPUT_LINES = 100
MAX_OUTPUT_LINE_CHARS = 1000
MAX_OUTPUT_CHARS = 20000


def format_json(json_content: Dict) -> str:
    content = ""
    for k in json_content.keys():
        content += f"{k}: {json_content[k]}\n"
    return content.strip()


def compress_lines(
        text: str,
        max_lines: int = MAX_OUTPUT_LINES,
        max_line_chars: int = MAX_OUTPUT_LINE_CHARS,
        max_chars: int = MAX_OUTPUT_CHARS,
) -> str:
    """
    Compress text by limiting line count, single-line length, and total chars.
    If the text is longer, keep the beginning and end, and replace the middle.
    """
    def truncate_line(line: str) -> str:
        if len(line) <= max_line_chars:
            return line
        omitted = len(line) - max_line_chars
        keep = max(1, (max_line_chars - 24) // 2)
        return (
            f"{line[:keep]}"
            f"... [{omitted} chars omitted] ..."
            f"{line[-keep:]}"
        )

    def truncate_text(content: str) -> str:
        if len(content) <= max_chars:
            return content
        omitted = len(content) - max_chars
        marker = f"\n... [{omitted} chars omitted] ...\n"
        available = max_chars - len(marker)
        if available <= 0:
            return marker[:max_chars]
        head_chars = available // 2
        tail_chars = available - head_chars
        return content[:head_chars] + marker + content[-tail_chars:]

    lines = [truncate_line(line) for line in text.splitlines()]

    if len(lines) <= max_lines:
        return truncate_text("\n".join(lines))

    # Reserve 1 line for the omission marker.
    head_lines = max_lines // 2
    tail_lines = max_lines - head_lines - 1
    omitted = len(lines) - head_lines - tail_lines

    compressed = (
        lines[:head_lines]
        + [f"... [{omitted} lines omitted] ..."]
        + lines[-tail_lines:]
    )

    return truncate_text("\n".join(compressed))


class RunTest(RepoTool):
    def __init__(self, docker_container: DockerContainer) -> None:
        self.supports_path_node_id = False
        self.repo_root = docker_container.repo_root
        description = """\
Run a test file using the repository's unit testing environment such as `pytest`. 
The test file must be located in the repository's test directory. 
Providing the path to a regular Python file or a debug file containing only `print` statements will cause test collection to fail. 
Specifying a particular test function or method with :: is not supported. 

**Note:**
This tool shows the test stdout and stderr results, but output from `print` statements is generally not displayed.
"""
        parameters = {
            "type": "object",
            "properties": {
                "test_file": {
                    "type": "string",
                    "description": (
                        "A test file to run. "
                        f'The path must be an absolute path under "{self.repo_root}". '
                        f'Example: "{self.repo_root}/tests/test_example.py". '
                        "Relative paths are not supported."
                    ),
                }
            },
            "required": ["test_file"],
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    def _split_test_target(self, test_target: str) -> Tuple[str, str]:
        if "::" not in test_target:
            return test_target, ""
        file_path, node_suffix = test_target.split("::", 1)
        return file_path, f"::{node_suffix}"

    @override
    def run(self, test_file: str) -> Tuple[bool, Dict, str]:
        if test_file.strip() == "":
            error = "test_file cannot be empty."
            return False, {"error": error}, error

        raw_target = (test_file or "").strip()

        if not raw_target:
            error = (
                'test_file "" must be an absolute file path under '
                f"{self.repo_root}."
            )
            return False, {"error": error}, error

        if not self.supports_path_node_id and "::" in raw_target:
            error = f'test_file "{raw_target}" uses a `::` node id suffix does not support.'
            return False, {"error": error}, error

        raw_path, node_suffix = self._split_test_target(raw_target)
        normalized_test_file = self.resolve_repo_path(raw_path)
        if normalized_test_file is None:
            error = self.repo_path_error(raw_path, param_name="test_file")
            return False, {"error": error}, error

        if not self.is_file(normalized_test_file):
            error = (
                f'test_file "{raw_target}" does not exist. '
                "Please pass an existing test file path."
            )
            return False, {"error": error}, error

        relative_path = os.path.relpath(normalized_test_file, self.repo_root)
        relative_test_file = f"{relative_path}{node_suffix}"

        test_cmd = get_mini_test_cmd(self.docker_container.repo_name, [relative_test_file])
        ret_code, stdout, stderr = self.docker_container.run_test_files(
            test_files=[relative_test_file],
            timeout=300,
            mode="mini"
        )

        compressed_stdout = compress_lines(stdout)
        compressed_stderr = compress_lines(stderr)
        output = (
            "<TEST_CMD>\n" + get_mini_display_test_cmd(repo_name=self.docker_container.repo_name, test_files=[relative_test_file]) + "\n</TEST_CMD>\n" +
            "\n<TEST_RESULTS>\n" + format_process_output(ret_code, compressed_stdout, compressed_stderr) + "\n</TEST_RESULTS>"
        )
        return True, {
            "test_cmd": test_cmd,
            "test_file": normalized_test_file,
            "ret_code": ret_code,
            "stdout": compressed_stdout,
            "stderr": compressed_stderr
        }, output
