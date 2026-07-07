import os
import shlex
from typing import Dict, Tuple, override, Set

from utils.docker_container import DockerContainer

from .repo_tool import RepoTool
from .tool_constants import AgentResources


TOOL_NAME = "create_test_file"


class CreateTestFile(RepoTool):
    def __init__(
            self,
            docker_container: DockerContainer,
            agent_resources: AgentResources,
    ) -> None:
        repo_root = docker_container.repo_root
        self.agent_resources = agent_resources

        description = """\
Create a new reproduction test file in the repository with the provided content. 
Use this tool only when you need to create a file that does not already exist. 
Missing directories in the target path will be created automatically, along with any required `__init__.py` files for Python packages.
"""
        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute file path to create. "
                        "The path must not already exist. "
                        f'The path must be under "{repo_root}", for example: "{repo_root}/tests/test_example.py". Relative paths are not supported.'
                    )
                },
                "content": {
                    "type": "string",
                    "description": "Full file content to write."
                }
            },
            "required": ["path", "content"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
            self,
            path: str,
            content: str,
            create_dirs: bool = True,
    ) -> Tuple[bool, Dict[str, int], str]:
        if not (path or "").strip():
            output = "Path cannot be empty."
            return False, {}, output

        if self.agent_resources.test_file is not None:
            output = (
                f"""Create new file failed: there is already an existing file: "{self.agent_resources.test_file}"."""
            )
            return False, {}, output

        normalized_path = self.resolve_repo_path(path)
        if normalized_path is None:
            output = self.repo_path_error(path)
            return False, {}, output

        parent_dir = os.path.dirname(normalized_path)
        if not parent_dir:
            output = "Invalid file path."
            return False, {}, output

        new_dirs: list[str] = []
        if not self.is_dir(parent_dir):
            if not create_dirs:
                output = f"Parent directory does not exist: {parent_dir}"
                return False, {}, output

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
                if init_path == normalized_path:
                    continue
                ok = self.docker_container.write_file_to_container(
                    remote_path=init_path,
                    content="",
                )
                if not ok:
                    output = f"Failed to write file: {init_path}"
                    return False, {}, output

        if self.path_exists(normalized_path):
            output = f"file already exists: {normalized_path}"
            return False, {}, output

        ok = self.docker_container.write_file_to_container(
            remote_path=normalized_path,
            content=content,
        )
        if not ok:
            output = f"Failed to write file: {normalized_path}"
            return False, {}, output

        self.agent_resources.create_test_file(normalized_path)
        output = f"Created file: {normalized_path}"
        return True, {
            "file_lines": content.count("\n") + 1 if content else 0
        }, output
