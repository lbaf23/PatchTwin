import os
import shlex
from typing import Any, Dict

from utils.docker_container import DockerContainer

from .base_tool import BaseTool


class RepoTool(BaseTool):
    def __init__(
            self,
            name: str,
            description: str,
            parameters: Dict[str, Any],
            docker_container: DockerContainer,
    ) -> None:
        self.docker_container = docker_container
        self.repo_root = docker_container.repo_root
        super().__init__(name, description, parameters)

    def resolve_repo_path(
            self,
            path: str | None,
            *,
            default_to_repo_root: bool = False,
            allow_relative: bool = False,
    ) -> str | None:
        raw_path = (path or "").strip()
        if not raw_path:
            return self.repo_root if default_to_repo_root else None

        if os.path.isabs(raw_path):
            normalized = os.path.normpath(raw_path)
        elif allow_relative:
            normalized = os.path.normpath(os.path.join(self.repo_root, raw_path))
        else:
            return None

        if normalized != self.repo_root and not normalized.startswith(self.repo_root + os.sep):
            return None

        return normalized

    def repo_path_error(
            self,
            path: str | None,
            *,
            param_name: str = "path",
            allow_relative: bool = False,
    ) -> str:
        raw_path = (path or "").strip()
        if raw_path and not allow_relative and not os.path.isabs(raw_path):
            return f'{param_name} "{raw_path}" must be an absolute path under {self.repo_root}.'
        return f'{param_name} "{raw_path}" must stay under {self.repo_root}.'

    def path_exists(self, normalized_path: str) -> bool:
        return self._test_path("-e", normalized_path)

    def is_file(self, normalized_path: str) -> bool:
        return self._test_path("-f", normalized_path)

    def is_dir(self, normalized_path: str) -> bool:
        return self._test_path("-d", normalized_path)

    def read_repo_file(self, normalized_path: str) -> str | None:
        if not self.is_file(normalized_path):
            return None
        content = self.docker_container.read_file_from_container(normalized_path)
        return content

    def is_test_file_path(self, normalized_path: str) -> bool:
        rel_path = os.path.relpath(normalized_path, self.repo_root)
        if rel_path.startswith(os.pardir + os.sep) or rel_path == os.pardir:
            return False

        filename = os.path.basename(rel_path).lower()
        return (
            (filename.startswith("test") and filename.endswith(".py"))
            or filename.endswith("test.py") or filename.endswith("tests.py")
        )

    def _test_path(self, flag: str, normalized_path: str) -> bool:
        ret_code, _, _ = self.docker_container.run(
            f"test {flag} {shlex.quote(normalized_path)}"
        )
        return ret_code == 0
