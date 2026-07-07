import shlex
from typing import override, Tuple

from utils.docker_container import DockerContainer

from .repo_tool import RepoTool
from .tool_constants import DEFAULT_EXCLUDE_DIRS, merge_exclude_dirs


TOOL_NAME = "glob_file"

class GlobFile(RepoTool):
    def __init__(self, docker_container: DockerContainer):
        repo_root = docker_container.repo_root

        description = """\
Recursively find files in a code repository by filename pattern.

Use this tool when you know the approximate filename or file extension but do not know the exact location.
It is especially useful for Python repositories, for example to find `*.py`, `test_*.py`, `conftest.py`, `pyproject.toml`, or files related to a module or feature name.

This tool matches filenames only, not file contents.
It returns absolute file paths, one per line.
"""

        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute directory path where the search should start. "
                        f'The path must be under "{repo_root}", for example: "{repo_root}/src". Relative paths are not supported.'
                    )
                },
                "pattern": {
                    "type": "string",
                    "description": "Filename glob pattern, such as `*.py`, `test_*.py`, `conftest.py`, or `*config*`."
                },
                "max_results": {
                    "type": "integer",
                    "description": (
                        "Maximum number of matched files to return. "
                        "Do not set this value to more than 200, to avoid generating excessively long results. The default value is 200."
                    ),
                    "default": 200,
                    "minimum": 1
                },
                "exclude_dirs": {
                    "type": "array",
                    "description": "Optional directory names to skip, such as `.git`, `venv`, `__pycache__`, `build`, or `dist`.",
                    "items": {"type": "string"},
                    "default": DEFAULT_EXCLUDE_DIRS,
                }
            },
            "required": ["path", "pattern"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
        self,
        path: str,
        pattern: str,
        max_results: int = 200,
        exclude_dirs: list[str] | None = None,
    ) -> Tuple[bool, str, str]:
        raw_path = (path or "").strip()
        pattern = (pattern or "").strip()

        if not raw_path:
            output = "path cannot be empty."
            return False, output, output
        if not pattern:
            output = "pattern cannot be empty."
            return False, output, output
        normalized_path = self.resolve_repo_path(raw_path)
        if normalized_path is None:
            output = self.repo_path_error(raw_path)
            return False, output, output

        if max_results <= 0:
            output = "max_results must be > 0."
            return False, output, output
        max_results = min(max_results, 200)

        exclude_dirs = merge_exclude_dirs(DEFAULT_EXCLUDE_DIRS, exclude_dirs)

        if not self.is_dir(normalized_path):
            output = f"directory does not exist: {normalized_path}"
            return False, output, output

        quoted_path = shlex.quote(normalized_path)
        quoted_pattern = shlex.quote(pattern)

        prune_parts = []
        for d in exclude_dirs:
            d = (d or "").strip()
            if d:
                prune_parts.append(f"-name {shlex.quote(d)}")

        prune_expr = ""
        if prune_parts:
            prune_expr = f"\\( {' -o '.join(prune_parts)} \\) -prune -o"

        command = (
            f"find {quoted_path} {prune_expr} -type f -name {quoted_pattern} -print | "
            f"sort | head -n {int(max_results)}"
        )

        ret_code, stdout, stderr = self.docker_container.run(command)

        if ret_code != 0:
            output = stderr.strip() or f"command failed with exit code {ret_code}"
            return False, output, output

        stdout = stdout.strip()

        if not stdout:
            output = "No files matched the pattern."
            return True, output, output

        output = stdout.strip()
        return True, output, output
