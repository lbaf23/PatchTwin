import logging
import os
import json
import ast
import shlex
from typing import override, Tuple

from utils.docker_container import DockerContainer
from .repo_tool import RepoTool
from .tool_constants import FILE_TYPE_PATTERNS


TOOL_NAME = "grep_search"
DEFAULT_LANGUAGE = "python"


def _normalize_language(language: str) -> str:
    normalized = (language or DEFAULT_LANGUAGE).strip().lower()
    normalized = normalized or DEFAULT_LANGUAGE
    if normalized not in FILE_TYPE_PATTERNS:
        supported = ", ".join(sorted(FILE_TYPE_PATTERNS))
        raise ValueError(
            f'Unsupported language "{language}". Supported languages: {supported}.'
        )
    return normalized


def _get_language_globs(language: str) -> list[str]:
    return FILE_TYPE_PATTERNS[language]


MATCH_MODES = {"literal", "regex"}


def _normalize_match_mode(
        match_mode: str | None,
) -> str:
    if match_mode is not None:
        normalized = match_mode.strip().lower()
        if normalized not in MATCH_MODES:
            supported = ", ".join(sorted(MATCH_MODES))
            raise ValueError(
                f'Unsupported match_mode "{match_mode}". Supported match modes: {supported}.'
            )
        return normalized

    return "literal"


_REGEX_LIKE_MARKERS = (
    ".*",
    ".+",
    "\\s",
    "\\d",
    "\\w",
    "\\b",
    "\\(",
    "\\)",
    "\\[",
    "\\]",
    "|",
    "(?",
    "[",
    "]",
    "{",
    "}",
)


def _looks_regex_like(pattern: str) -> bool:
    return any(marker in pattern for marker in _REGEX_LIKE_MARKERS)


class _DefinitionRangeCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.class_depth = 0
        self.definition_ranges: dict[int, tuple[str, int, int]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        end_line = getattr(node, "end_lineno", node.lineno)
        self.definition_ranges[node.lineno] = ("class", node.lineno, end_line)
        self.class_depth += 1
        self.generic_visit(node)
        self.class_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function_like(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function_like(node)

    def _record_function_like(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        end_line = getattr(node, "end_lineno", node.lineno)
        kind = "method" if self.class_depth > 0 else "function"
        self.definition_ranges[node.lineno] = (kind, node.lineno, end_line)
        self.generic_visit(node)


def _collect_definition_ranges(file_content: str) -> dict[int, tuple[str, int, int]]:
    try:
        tree = ast.parse(file_content)
    except SyntaxError:
        # logging.warning("Failed to parse file content for definition range annotations.")
        return {}

    collector = _DefinitionRangeCollector()
    collector.visit(tree)
    return collector.definition_ranges


def _annotate_definition_line(
        line_text: str,
        definition_kind: str,
        start_line: int,
        end_line: int
) -> str:
    return f"{line_text} ({definition_kind}_range: {start_line}-{end_line})"


def _annotate_file_section(
        current_path: str,
        current_lines: list[str],
        docker_container: DockerContainer,
        language: str
) -> list[str]:
    if not current_lines:
        return current_lines
    if language != "python":
        return current_lines

    file_content = docker_container.read_file_from_container(current_path)
    if not file_content:
        return current_lines

    definition_ranges = _collect_definition_ranges(file_content)
    annotated_lines: list[str] = []

    for rendered_line in current_lines:
        if rendered_line == "...":
            annotated_lines.append(rendered_line)
            continue

        prefix = rendered_line[0]
        line_payload = rendered_line[1:]
        line_no_text, separator, line_text = line_payload.partition("|")
        if separator != "|":
            annotated_lines.append(rendered_line)
            continue

        try:
            line_no = int(line_no_text)
        except ValueError:
            annotated_lines.append(rendered_line)
            continue

        definition_range = definition_ranges.get(line_no)
        if definition_range is not None:
            definition_kind, start_line, end_line = definition_range
            line_text = _annotate_definition_line(
                line_text=line_text,
                definition_kind=definition_kind,
                start_line=start_line,
                end_line=end_line
            )

        annotated_lines.append(f"{prefix}{line_no}|{line_text}")

    return annotated_lines


def _format_search_output(
        raw_output: str,
        docker_container: DockerContainer,
        language: str,
        max_results: int,
) -> str:
    # `max_results` here is the global total match cap for the final rendered output.
    # ripgrep's own --max-count is still applied earlier as a per-file cap.

    file_sections: list[str] = []
    current_path: str | None = None
    current_lines: list[str] = []
    previous_line_number: int | None = None
    match_count = 0
    def flush_current_file() -> None:
        nonlocal current_path, current_lines, previous_line_number
        if current_path is None:
            return
        annotated_lines = _annotate_file_section(current_path, current_lines, docker_container, language)
        file_sections.append("\n".join([f"File: {current_path}", *annotated_lines]))
        current_path = None
        current_lines = []
        previous_line_number = None

    for raw_line in raw_output.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            # logging.warning("Failed to parse ripgrep JSON line: %s", raw_line)
            continue

        event_type = event.get("type")
        data = event.get("data", {})

        if event_type == "match":
            if match_count >= max_results:
                break
            match_count += 1

        if event_type == "begin":
            flush_current_file()
            current_path = data.get("path", {}).get("text")
            current_lines = []
            previous_line_number = None
            continue

        if event_type == "end":
            flush_current_file()
            continue

        if event_type not in {"match", "context"}:
            continue

        path = data.get("path", {}).get("text")
        if path is None:
            continue
        if current_path != path:
            flush_current_file()
            current_path = path
            current_lines = []
            previous_line_number = None

        line_number = data.get("line_number")
        if line_number is None:
            continue

        line_text = data.get("lines", {}).get("text", "")
        line_text = line_text.rstrip("\n")
        prefix = ">" if event_type == "match" else " "
        if previous_line_number is not None and line_number > previous_line_number + 1:
            current_lines.append("...")
        current_lines.append(f"{prefix}{line_number}|{line_text}")
        previous_line_number = line_number

    flush_current_file()
    return "\n------\n".join(file_sections)


class GrepSearch(RepoTool):
    def __init__(self, docker_container: DockerContainer):
        repo_root = docker_container.repo_root
        description = f"""\
Search for code or text under an absolute repository path inside {repo_root} using ripgrep.

Use this tool for precise repository search when you already have a concrete target:
an identifier, literal string, error message, import path, config key, function call,
class name, or simple regex.

Returns:
- File-grouped results with exact line numbers.
- `>LINE|TEXT` = matched line
- ` LINE|TEXT` = context line
- `...` = skipped lines between regions
- Python definition lines may include function/method/class ranges

Rules:
- `path` must be an absolute path under `{repo_root}`, relative paths are not supported
- Prefer the narrowest path possible
- `max_results` is the max total number of returned matches
- `context_lines` controls surrounding context
""" + """
Match mode:
- Prefer `match_mode="literal"` for exact text, identifiers, function calls, strings, error messages, and punctuation-heavy text.
- Use `match_mode="regex"` only when you intentionally need regex features such as:
  - `.*`
  - `\\s+`
  - `foo|bar`
  - optional fragments like `colou?r`
  - word boundaries like `\\bname\\b`

Pattern usage:
- In `match_mode="literal"`, `pattern` is searched exactly as text.
  - Do not regex-escape punctuation.
  - Correct: `pattern="F('end') - F('start')"`
  - Incorrect: `pattern="F\\('end'\\) - F\\('start'\\)"`

- In `match_mode="regex"`, `pattern` must be the final ripgrep regex.
  - Escape regex metacharacters when they should be matched literally:
    `. ( ) [ ] { } ? + * | ^ $ \\`
  - To match literal `func(`, use `pattern="func\\("`.
  - To match flexible whitespace, use `\\s*` or `\\s+`.

Regex notes:
- Common valid regex forms:
  - `foo.*bar`
  - `foo\\s+bar`
  - `foo|bar`
  - `colou?r`
  - `\\bname\\b`
- ripgrep default regex does not support lookaround or backreferences.
- Avoid:
  - `(?=...)`
  - `(?!...)`
  - `(?<=...)`
  - `(?<!...)`
  - `\\1`

Examples:
- Exact function call:
  - `pattern="F('end') - F('start')", match_mode="literal"`
- Flexible function call:
  - `pattern="F\\(['\\"]end['\\"]\\)\\s*-\\s*F\\(['\\"]start['\\"]\\)", match_mode="regex"`
- Search for either class:
  - `pattern="class.*TemporalSubtractionTests|class.*DurationExpressionTests", match_mode="regex"`

Other:
- `use_case_sensitive=false` means ignore case
- `use_case_sensitive=true` means respect case
- `use_word_match=true` applies ripgrep whole-word matching
- Supported languages: python, javascript, typescript, java, go, rust, c, cpp
- Invalid args raise errors
- No matches is not a tool failure
"""
        parameters = {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Absolute path to the directory or file to search. "
                        f'The path must be under "{repo_root}", for example: "{repo_root}/src", "{repo_root}/src/main.py". Relative paths are not supported.'
                    )
                },
                "pattern": {
                    "type": "string",
                    "description": (
                        "The literal string or final ripgrep regular expression to search for. "
                        "Set `match_mode=literal` for exact text search. "
                        "Set `match_mode=regex` only when regex matching is required. "
                        "When regex is enabled, provide the final pattern seen by ripgrep, not a host-language escaped representation. "
                        "For exact text containing punctuation such as `(` or `.`, prefer literal search."
                    )
                },
                "match_mode": {
                    "type": "string",
                    "enum": ["literal", "regex"],
                    "description": (
                        'How to interpret `pattern`. Use "literal" for exact fixed-string search. '
                        'Use "regex" only when regex features like `.*`, `|`, `\\s+`, or `\\b` are intended.'
                    )
                },
                "language": {
                    "type": "string",
                    "description": (
                        "Source language filter. Supported values: "
                        "python, javascript, typescript, java, go, rust, c, cpp. "
                        "Default is 'python'."
                    )
                },
                "context_lines": {
                    "type": "integer",
                    "description": (
                        "Number of surrounding lines to include before and after each match. "
                        "Default is 2."
                    )
                },
                "max_results": {
                    "type": "integer",
                    "description": (
                        "Maximum total number of matched results to return across all files. "
                        "Do not set this value to more than 100, to avoid generating excessively long results. "
                        "The default value is 100."
                    )
                },
                "use_word_match": {
                    "type": "boolean",
                    "description": (
                        "If true, match `pattern` only as a complete word. "
                        "Useful to avoid partial identifier matches. Default is false."
                    )
                },
                "use_case_sensitive": {
                    "type": "boolean",
                     "description": (
                        "Whether matching should respect case. Default is false."
                    )
                },
            },
            "required": ["path", "pattern", "match_mode"]
        }
        super().__init__(TOOL_NAME, description, parameters, docker_container)

    @override
    def run(
            self,
            path: str,
            pattern: str,
            match_mode: str,
            language: str = DEFAULT_LANGUAGE,
            context_lines: int = 2,
            max_results: int = 100,
            use_word_match: bool = False,
            use_case_sensitive: bool = False,
    ) -> Tuple[bool, str, str]:
        if not (path or "").strip():
            error_msg = "Error: path cannot be empty."
            return False, error_msg, error_msg

        path = path.strip()
        if not os.path.isabs(path):
            error_msg = (
                f'Error: path must be an absolute path under "{self.docker_container.repo_root}". '
                "Relative paths are not supported."
            )
            return False, error_msg, error_msg

        container_path = self.resolve_repo_path(path)
        if container_path is None:
            error_msg = f"Error: {self.repo_path_error(path, param_name='path')}"
            return False, error_msg, error_msg

        if not pattern:
            error_msg = "Error: pattern cannot be empty."
            return False, error_msg, error_msg
        try:
            normalized_language = _normalize_language(language)
        except ValueError as exc:
            error_msg = f"Error: {exc}"
            return False, error_msg, error_msg

        try:
            normalized_match_mode = _normalize_match_mode(match_mode)
        except ValueError as exc:
            error_msg = f"Error: {exc}"
            return False, error_msg, error_msg

        if context_lines < 0:
            error_msg = "Error: context_lines must be >= 0."
            return False, error_msg, error_msg
        if max_results <= 0:
            error_msg = "Error: max_results must be > 0."
            return False, error_msg, error_msg

        ripgrep_args = [
            "rg",
            "--json",
            "--line-number",
            "--with-filename",
            "--max-columns",
            "500",
        ]
        for glob in _get_language_globs(normalized_language):
            ripgrep_args.extend(["--glob", glob])
        if normalized_match_mode == "literal":
            ripgrep_args.append("--fixed-strings")
        if use_word_match:
            ripgrep_args.append("--word-regexp")
        ripgrep_args.append("--case-sensitive" if use_case_sensitive else "--ignore-case")
        ripgrep_args.extend(["--context", str(context_lines)])
        if max_results:
            max_results = min(max_results, 100)
            ripgrep_args.extend(["--max-count", str(max_results)])
        ripgrep_args.extend([pattern, container_path])

        command = " ".join(shlex.quote(arg) for arg in ripgrep_args)

        ret_code, stdout, stderr = self.docker_container.run(command)
        # rg exit code semantics:
        # 0 = matches found
        # 1 = no matches found
        # 2 = search error / invalid regex / other execution problem
        if ret_code == 1 and not stderr:
            output = f"No matches found for {pattern!r} in {container_path}."
            if normalized_match_mode == "literal" and _looks_regex_like(pattern):
                output += (
                    "\n\nNote: the pattern contains regex-like tokens, but "
                    '`match_mode="literal"` was used. '
                    'If you intended a regular expression search, retry with `match_mode="regex"`. '
                    "If you intended exact text search, remove unnecessary regex escaping."
                )
            return True, output, output

        if ret_code not in {0, 1}:
            error_msg = (
                stderr.strip()
                or f"ripgrep failed with exit code {ret_code} while searching for {pattern!r} in {container_path}."
            )
            return False, error_msg, error_msg

        formatted_output = _format_search_output(
            stdout,
            self.docker_container,
            normalized_language,
            max_results
        )
        output = formatted_output or stderr.strip() or f"Error: command failed with exit code {ret_code}."
        return True, output, output
