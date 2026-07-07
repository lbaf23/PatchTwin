from typing import List, Dict
import re


def format_edit_block_result(apply_res: List[Dict]) -> str:
    res = "=== Edit Block Results ===\n"
    for r in apply_res:
        res += f"""Extracted: {r["extracted"]}, Applied: {r["applied"]}, {r["message"]}\n"""
    return res.strip()


def format_process_output(ret_code: int, stdout: str, stderr: str) -> str:
    return f"""\
Return code: {ret_code}
--- STDOUT ---
{stdout}
--- STDERR ---
{stderr}"""


def _clean(text: str) -> str:
    return (text or "").replace("\r\n", "\n").strip()

def _truncate_block(text: str, max_lines: int = 80) -> str:
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head = lines[: max_lines // 2]
    tail = lines[-max_lines // 2 :]
    return "\n".join(head + ["... (omitted) ..."] + tail)

def _extract_between(text: str, start_pat: str, end_pats: List[str]) -> str:
    m = re.search(start_pat, text, re.MULTILINE)
    if not m:
        return ""
    start = m.start()
    end = len(text)
    for ep in end_pats:
        m2 = re.search(ep, text[m.end():], re.MULTILINE)
        if m2:
            end = min(end, m.end() + m2.start())
    return text[start:end].strip()

def _extract_pytest_failure_blocks(text: str, max_failures: int = 3) -> List[str]:
    """
    提取 pytest 的失败详情块：
    从 '=== FAILURES ===' 到 '=== short test summary info ===' 之间，
    按失败 case 分块。
    """
    failures_section = _extract_between(
        text,
        r"^=+\s*FAILURES\s*=+$",
        [
            r"^=+\s*PASSES\s*=+$",
            r"^=+\s*short test summary info\s*=+$",
            r"^=+\s*\d+ .* in .* =+$",
        ],
    )
    if not failures_section:
        return []

    lines = failures_section.splitlines()
    blocks = []
    current = []

    # pytest 失败块通常以这种线开头：
    # ____ test_xxx ____
    header_re = re.compile(r"^_{3,} .* _{3,}$")

    for line in lines:
        if header_re.match(line):
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [_truncate_block(b, 60) for b in blocks[:max_failures]]

def _extract_pytest_summary(text: str) -> str:
    # 优先取 short test summary info 后面的 FAILED/PASSED/SKIPPED 列表 + 最终统计行
    short_summary = _extract_between(
        text,
        r"^=+\s*short test summary info\s*=+$",
        [r"^--- STDERR ---$", r"^--- STDOUT ---$"],
    )

    final_stats = ""
    m = re.search(
        r"^=+ .*?((\d+\s+failed)|(\d+\s+passed)|(\d+\s+skipped)|(\d+\s+errors?)).*? in .*=+$",
        text,
        re.MULTILINE,
    )
    if m:
        final_stats = m.group(0).strip()

    parts = []
    if short_summary:
        # 只保留 FAILED / ERROR / 最多少量 PASSED/SKIPPED 统计信息
        useful_lines = []
        for line in short_summary.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(("FAILED ", "ERROR ", "PASSED ", "SKIPPED ")):
                useful_lines.append(s)

        # PASSED 太多时只保留失败/错误/跳过
        failed_or_error = [x for x in useful_lines if x.startswith(("FAILED ", "ERROR "))]
        skipped = [x for x in useful_lines if x.startswith("SKIPPED ")]
        passed = [x for x in useful_lines if x.startswith("PASSED ")]

        if failed_or_error:
            parts.append("\n".join(failed_or_error[:10]))
        if skipped:
            parts.append("\n".join(skipped[:5]))
        if not failed_or_error and passed:
            parts.append("\n".join(passed[:10]))

    if final_stats:
        parts.append(final_stats)

    return "\n\n".join(p for p in parts if p).strip()

def _format_pytest(stdout_text: str, stderr_text: str) -> str:
    combined = "\n".join([x for x in [stdout_text, stderr_text] if x]).strip()

    # 收集概览信息
    summary_bits = []

    m = re.search(r"^collected\s+(\d+)\s+items", combined, re.MULTILINE)
    if m:
        summary_bits.append(f"Collected: {m.group(1)} tests")

    # 取最终统计行
    stats_line = ""
    m = re.search(
        r"^=+ .*?((\d+\s+failed)|(\d+\s+passed)|(\d+\s+skipped)|(\d+\s+errors?)).*? in .*=+$",
        combined,
        re.MULTILINE,
    )
    if m:
        stats_line = m.group(0).strip()
        summary_bits.append(stats_line)

    # 短摘要
    short_summary = _extract_pytest_summary(combined)

    # 失败详情
    failure_blocks = _extract_pytest_failure_blocks(combined, max_failures=3)

    parts = []
    if summary_bits:
        parts.append("Summary:\n" + "\n".join(summary_bits))
    if short_summary:
        parts.append("Failed cases:\n" + short_summary)
    if failure_blocks:
        parts.append("Failure details:\n" + "\n\n".join(failure_blocks))

    # 没提取到就兜底返回最后 80 行
    if not parts:
        tail = "\n".join(combined.splitlines()[-80:])
        return _truncate_block(tail, 80)

    return "\n\n".join(parts).strip()


def _extract_unittest_error_blocks(text: str, max_failures: int = 3) -> List[str]:
    """
    提取 unittest / Django 风格中的 ERROR/FAIL 块
    例如：
    ======================================================================
    ERROR: test_xxx (...)
    ----------------------------------------------------------------------
    Traceback ...
    """
    pattern = re.compile(
        r"^=+\n(?:ERROR|FAIL): .*?(?=^=+\n(?:ERROR|FAIL): |\n^Ran \d+ tests|\n^FAILED |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    blocks = pattern.findall(text)
    return [_truncate_block(b.strip(), 60) for b in blocks[:max_failures]]


def _extract_unittest_summary(text: str) -> str:
    parts = []

    m = re.search(r"^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", text, re.MULTILINE)
    if m:
        parts.append(f"Ran {m.group(1)} tests in {m.group(2)}s")

    m = re.search(r"^(FAILED\s*\([^)]+\)|OK(?:\s*\([^)]+\))?)$", text, re.MULTILINE)
    if m:
        parts.append(m.group(1))

    return "\n".join(parts).strip()


def _extract_unittest_failed_cases(text: str) -> List[str]:
    cases = []
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^(ERROR|FAIL): ", s):
            cases.append(s)
    return cases[:10]


def _format_django(stdout_text: str, stderr_text: str) -> str:
    combined = "\n".join([x for x in [stdout_text, stderr_text] if x]).strip()

    summary = _extract_unittest_summary(combined)
    failed_cases = _extract_unittest_failed_cases(combined)
    error_blocks = _extract_unittest_error_blocks(combined, max_failures=3)

    parts = []
    if summary:
        parts.append("Summary:\n" + summary)
    if failed_cases:
        parts.append("Failed cases:\n" + "\n".join(failed_cases))
    if error_blocks:
        parts.append("Failure details:\n" + "\n\n".join(error_blocks))

    if not parts:
        tail = "\n".join(combined.splitlines()[-80:])
        return _truncate_block(tail, 80)

    return "\n\n".join(parts).strip()


def summary_run_test_result(repo_name: str, stdout: str, stderr: str) -> str:
    stdout = _clean(stdout)
    stderr = _clean(stderr)

    if not stdout and not stderr:
        return ""

    # 仓库定制
    if repo_name == "django/django":
        return _format_django(stdout, stderr)

    if repo_name in {
        "astropy/astropy",
        "scikit-learn/scikit-learn",
        "mwaskom/seaborn",
        "sphinx-doc/sphinx",
        "sympy/sympy",
    }:
        return _format_pytest(stdout, stderr)

    # 自动识别：优先 pytest，其次 unittest
    combined = "\n".join([x for x in [stdout, stderr] if x]).strip()

    if "short test summary info" in combined or "=== FAILURES ===" in combined or "collected " in combined:
        return _format_pytest(stdout, stderr)

    if re.search(r"^Ran\s+\d+\s+tests?\s+in\s+[0-9.]+s", combined, re.MULTILINE):
        return _format_django(stdout, stderr)

    # 最后兜底：返回尾部关键内容
    return _truncate_block(combined, 80)
