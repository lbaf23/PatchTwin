import shlex
import os
from typing import Dict, Tuple, override, Set

from utils.docker_container import DockerContainer

from .repo_tool import RepoTool
from .tool_constants import AgentResources
from . import create_test_file


TOOL_NAME = "move_test_file"


class MoveTestFile(RepoTool):
    def __init__(
            self,
            docker_container: DockerContainer,
            agent_resources: AgentResources,
    ) -> None:
        repo_root = docker_container.repo_root
        self.agent_resources = agent_resources

        description = f"""Move (and rename) the test file previously created using the `{create_test_file.TOOL_NAME}` tool."""
        parameters = {
            "type": "object",
            "properties": {
                "old_path": {
                    "type": "string",
                    "description": (
                        "Absolute file path to the old file to move. "
                        f"The path must have been created with `{create_test_file.TOOL_NAME}`, "
                        f'for example: "{repo_root}/tests/test_example.py". '
                        "Relative paths are not supported."
                    )
                },
                "new_path": {
                    "type": "string",
                    "description": (
                        "Absolute file path to the target file path. "
                        f'The path must be under "{repo_root}" and must not already exist, '
                        f'for example: "{repo_root}/tests/moduleA/test_example.py". '
                        "Relative paths are not supported."
                    )
                }
            },
            "required": ["old_path", "new_path"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(self, old_path: str, new_path: str) -> Tuple[bool, Dict[str, int], str]:
        if not (old_path or "").strip():
            output = "Old path cannot be empty."
            return False, {}, output

        if not (new_path or "").strip():
            output = "New path cannot be empty."
            return False, {}, output

        if self.agent_resources.test_file is None:
            output = (
                f"Move file failed: can only move a file that previously created by the `{create_test_file.TOOL_NAME}` tool."
            )
            return False, {}, output

        normalized_old_path = self.resolve_repo_path(old_path)
        if normalized_old_path is None:
            output = self.repo_path_error(old_path)
            return False, {}, output

        normalized_new_path = self.resolve_repo_path(new_path)
        if normalized_new_path is None:
            output = self.repo_path_error(new_path)
            return False, {}, output

        if normalized_old_path != self.agent_resources.test_file:
            output = (
                f"Move file failed: can only move a file that previously created by the `{create_test_file.TOOL_NAME}` tool: "
                f'"{self.agent_resources.test_file}"'
            )
            return False, {}, output

        if normalized_old_path == normalized_new_path:
            output = "Move file failed: old path and new path are the same."
            return False, {}, output

        if not self.path_exists(normalized_old_path):
            output = f"Move file failed: old file does not exist: {normalized_old_path}"
            return False, {}, output

        if self.path_exists(normalized_new_path):
            output = f"Move file failed: target file already exists: {normalized_new_path}"
            return False, {}, output

        parent_dir = os.path.dirname(normalized_new_path)
        if not parent_dir:
            output = "Invalid target file path."
            return False, {}, output

        new_dirs: list[str] = []
        if not self.is_dir(parent_dir):
            current_dir = parent_dir
            while current_dir != self.repo_root and not self.is_dir(current_dir):
                new_dirs.append(current_dir)
                current_dir = os.path.dirname(current_dir)
            new_dirs.reverse()

            mkdir_code, _, mkdir_stderr = self.docker_container.run(
                f"mkdir -p {shlex.quote(parent_dir)}"
            )
            if mkdir_code != 0:
                output = mkdir_stderr.strip() or f"Failed to create parent directory: {parent_dir}"
                return False, {}, output

            for new_dir in new_dirs:
                init_path = os.path.join(new_dir, "__init__.py")
                if init_path == normalized_new_path:
                    continue
                if not self.path_exists(init_path):
                    ok = self.docker_container.write_file_to_container(
                        remote_path=init_path,
                        content="",
                    )
                    if not ok:
                        output = f"Failed to write file: {init_path}"
                        return False, {}, output

        content = self.docker_container.read_file_from_container(normalized_old_path)

        move_code, _, move_stderr = self.docker_container.run(
            f"mv {shlex.quote(normalized_old_path)} {shlex.quote(normalized_new_path)}"
        )
        if move_code != 0:
            output = move_stderr.strip() or (
                f"Failed to move file: {normalized_old_path} -> {normalized_new_path}"
            )
            return False, {}, output

        self.agent_resources.create_test_file(normalized_new_path)

        output = f"Moved file: {normalized_old_path} -> {normalized_new_path}"
        return True, {
            "file_lines": content.count("\n") + 1 if content else 0
        }, output
