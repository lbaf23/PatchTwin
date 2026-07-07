from typing import override, Tuple

from utils.docker_container import DockerContainer

from .repo_tool import RepoTool


TOOL_NAME = "read_file"
MAX_READ_LINES = 200


class ReadFile(RepoTool):
    def __init__(self, docker_container: DockerContainer) -> None:
        repo_root = docker_container.repo_root

        description = """\
Read a file from the repository, optionally for a specific line range.

Use this tool after locating a relevant file with repository navigation tools.
It is useful for inspecting source code, tests, configuration files, scripts, or documentation.

The tool returns at most 200 lines per call.
Each returned line is prefixed with its 1-based line number.
Use `start_line` and `end_line` to focus on a specific region of a file.
"""

        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute file path to read. "
                        f'The path must be under "{repo_root}", for example: "{repo_root}/src/main.py". Relative paths are not supported.'
                    )
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line number to include, using 1-based indexing. If omitted, reading starts from the beginning of the file."
                },
                "end_line": {
                    "type": "integer",
                    "description": f"Last line number to include, inclusive. If omitted, reading continues until the end of the file or the {MAX_READ_LINES}-line limit."
                }
            },
            "required": ["path"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None
    ) -> Tuple[bool, str, str]:
        if not (path or "").strip():
            output = "path cannot be empty."
            return False, output, output
        normalized_path = self.resolve_repo_path(path)
        if normalized_path is None:
            output = self.repo_path_error(path)
            return False, output, output
        if start_line is not None and start_line <= 0:
            output = "start_line must be >= 1."
            return False, output, output
        if end_line is not None and end_line <= 0:
            output = "end_line must be >= 1."
            return False, output, output
        if start_line is not None and end_line is not None and end_line < start_line:
            output = "end_line must be >= start_line."
            return False, output, output

        content = self.read_repo_file(normalized_path)
        if content is None:
            output = f"file does not exist or is not readable: {normalized_path}"
            return False, output, output

        lines = content.splitlines()
        first_line = start_line or 1

        if lines and first_line > len(lines):
            output = f"start_line {first_line} is beyond end of file ({len(lines)} lines)."
            return False, output, output

        requested_end = end_line if end_line is not None else len(lines)
        last_line = min(requested_end, first_line + MAX_READ_LINES - 1, len(lines))

        rendered_lines = [
            f"{line_no}|{lines[line_no - 1]}"
            for line_no in range(first_line, last_line + 1)
        ]

        body = "\n".join(rendered_lines) if rendered_lines else "(empty file)"

        suffix = ""
        if last_line < min(requested_end, len(lines)):
            suffix = f"\n... truncated to {MAX_READ_LINES} lines starting at line {first_line}"

        output = f"File: {normalized_path}\n{body}{suffix}"
        return True, output, output
