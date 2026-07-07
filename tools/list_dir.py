import shlex
from typing import override, Tuple
import os
from utils.docker_container import DockerContainer
from fnmatch import fnmatch

from .repo_tool import RepoTool
from .tool_constants import DEFAULT_EXCLUDE_DIRS, FILE_TYPE_PATTERNS, merge_exclude_dirs


TOOL_NAME = "list_dir"


class ListDir(RepoTool):
    def __init__(self, docker_container: DockerContainer) -> None:
        repo_root = docker_container.repo_root

        description = """\
List files and directories under a repository path.

Use this tool to inspect repository structure before reading or editing files.
It is useful for discovering source packages, test directories, configuration files, and overall module layout.

The tool returns paths relative to the requested path.
Directories are always included. Files can be filtered by file type.
"""
        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute directory path to inspect. "
                        f'The path must be under "{repo_root}", for example: "{repo_root}/src". Relative paths are not supported.'
                    )
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum recursion depth. `1` lists direct children only, `2` includes one more nested level, and values below `0` remove the depth limit. Default is 2."
                },
                "file_type": {
                    "type": "string",
                    "description": (
                        "Optional file type filter, such as `python`, `javascript`, `typescript`, `java`, `go`, `rust`, or `cpp`. "
                        "Directories are always shown. Empty string disables file filtering. Default is `python`."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return, including both files and directories. "
                    "Do not set this value to more than 1000, to avoid generating excessively long results. The default value is 1000."
                },
                "include_hidden": {
                    "type": "boolean",
                    "description": "Whether to include hidden files and directories. `.git` and virtual environment directories are still excluded. Default is false."
                },
                "exclude_dirs": {
                    "type": "array",
                    "description": "Optional directory names to skip, such as `__pycache__`, `node_modules`, `build`, or `dist`.",
                    "items": {"type": "string"},
                    "default": DEFAULT_EXCLUDE_DIRS,
                }
            },
            "required": ["path"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
        self,
        path: str,
        max_depth: int = 2,
        file_type: str = "python",
        max_results: int = 1000,
        include_hidden: bool = False,
        exclude_dirs: list[str] | None = None,
    ) -> Tuple[bool, str, str]:
        if not (path or "").strip():
            error_msg = "Error: path cannot be empty."
            return False, error_msg, error_msg
        container_path = self.resolve_repo_path(path, default_to_repo_root=True)
        if container_path is None:
            error_msg = f"Error: {self.repo_path_error(path)}"
            return False, error_msg, error_msg
        if max_depth == 0:
            output = _format_tree(container_path, [])
            return True, output, output
        if max_results <= 0:
            error_msg = "Error: max_results must be > 0."
            return False, error_msg, error_msg
        max_results = min(max_results, 1000)

        exclude_dirs = merge_exclude_dirs(DEFAULT_EXCLUDE_DIRS, exclude_dirs)

        prune_parts = [f"-name {shlex.quote(dirname)}" for dirname in exclude_dirs]
        if not include_hidden:
            prune_parts.append("-name '.*'")

        prune_clause = " -o ".join(prune_parts)
        maxdepth_clause = "" if max_depth < 0 else f"-maxdepth {max_depth}"

        command = f"""\
if [ ! -e {shlex.quote(container_path)} ]; then
  echo 'Error: path "{container_path}" does not exist.'
elif [ -f {shlex.quote(container_path)} ]; then
  printf '%s\\n' {shlex.quote(container_path)}
else
  find {shlex.quote(container_path)} -mindepth 1 {maxdepth_clause} \\
    \\( {prune_clause} \\) -prune -o \\
    \\( -type d -printf '%p/\\n' -o -print \\) | sort
fi"""
        ret_code, stdout, stderr = self.docker_container.run(command)
        result = stdout.strip() or stderr.strip()
        if ret_code != 0:
            error_msg = result or f"Error: command failed with exit code {ret_code}."
            return False, error_msg, error_msg
        if result.startswith("Error:"):
            return False, result, result

        try:
            suffixes = _get_suffixes_for_language(file_type)
        except ValueError as exc:
            error_msg = f"Error: {exc}"
            return False, error_msg, error_msg

        if result == container_path:
            if suffixes and not any(container_path.endswith(s) for s in suffixes):
                output = f"{container_path}\n    (no files found in {container_path})"
                return True, output, output
            output = container_path
            return True, output, output

        raw_entries = [line for line in result.splitlines() if line.strip()]
        entries = _filter_entries(raw_entries, suffixes)
        truncated = len(entries) > max_results
        if truncated:
            entries = entries[:max_results]

        formatted = _format_tree(container_path, entries)
        if not entries:
            formatted += f"\n    (no files found in {container_path})"
        if truncated:
            formatted += f"\n\n... truncated to first {max_results} entries"
        return True, formatted, formatted


def _format_tree(root_path: str, entries: list[str]) -> str:
    root_display = root_path.rstrip("/") or "/"
    output = [f"{root_display}/"]

    for entry in entries:
        normalized_entry = entry.rstrip("/")
        rel_path = os.path.relpath(normalized_entry, root_path)
        if rel_path == ".":
            continue

        parts = rel_path.split(os.sep)
        indent = "    " * len(parts)
        name = parts[-1]
        if entry.endswith("/"):
            name += "/"
        output.append(f"{indent}{name}")

    return "\n".join(output)


def _get_suffixes_for_language(language: str) -> list[str]:
    if not language:
        return []
    normalized = language.strip().lower()
    if normalized not in FILE_TYPE_PATTERNS:
        raise ValueError(f"Unsupported language: {language}")
    return FILE_TYPE_PATTERNS[normalized]


def _filter_entries(entries: list[str], patterns: list[str]) -> list[str]:
    if not patterns:
        return entries

    return [
        entry for entry in entries
        if entry.endswith("/") or any(fnmatch(os.path.basename(entry), p) for p in patterns)
    ]
