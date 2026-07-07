from typing import List


FILE_TYPE_PATTERNS = {
    "python": ["*.py", "*.pyi"],
    "javascript": ["*.js", "*.jsx", "*.mjs", "*.cjs"],
    "typescript": ["*.ts", "*.tsx", "*.mts", "*.cts"],
    "java": ["*.java"],
    "go": ["*.go"],
    "rust": ["*.rs"],
    "cpp": ["*.cc", "*.cpp", "*.cxx", "*.hpp", "*.hh", "*.hxx"],
    "c": ["*.c", "*.h"],
    "csharp": ["*.cs"],
    "php": ["*.php"],
    "ruby": ["*.rb"],
    "swift": ["*.swift"],
    "kotlin": ["*.kt", "*.kts"],
    "scala": ["*.scala"],
    "shell": ["*.sh", "*.bash"],
    "yaml": ["*.yml", "*.yaml"],
    "toml": ["*.toml"],
    "json": ["*.json"],
}

DEFAULT_EXCLUDE_DIRS = [
    ".git",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
    ".venv",
    "venv",
]


class AgentResources:
    def __init__(self):
        self.test_file = None

    def create_test_file(self, test_file: str) -> None:
        self.test_file = test_file

    def delete_test_file(self) -> None:
        self.test_file = None

    def get_created_files(self) -> List[str]:
        if self.test_file:
            return [self.test_file]
        else:
            return []


def merge_exclude_dirs(*groups) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()

    for group in groups:
        if not group:
            continue
        for dirname in group:
            normalized = (dirname or "").strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            merged.append(normalized)

    return merged
