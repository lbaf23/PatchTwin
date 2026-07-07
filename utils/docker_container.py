import logging
import io
import tarfile
import time
import uuid
import shlex
from pathlib import Path
from typing import Dict, Tuple, List, Union
import docker
import re
import os

from .hash_utils import hash_string


def extract_test_files(test_patch: str) -> List[str]:
    files = re.findall(r'^\+\+\+ b/(.*)', test_patch, re.MULTILINE)
    extracted_files = []
    for f in set(files):
        if f != "/dev/null":
            extracted_files.append(f)
    return extracted_files


def _normalize_django_test_target(test_target: str) -> str:
    if "::" in test_target:
        test_target = test_target.replace("::", ".")

    if "/" in test_target or test_target.endswith(".py"):
        test_target = test_target.replace("/", ".").replace(".py", "")
        if test_target.startswith("tests."):
            test_target = test_target[len("tests."):]

    return test_target


def get_official_test_cmd(repo_name: str, test_files: List[str]) -> str:
    """
    Same as swebench https://github.com/swe-bench/SWE-bench
    """
    if repo_name == "sympy/sympy":
        test_files = " ".join(test_files)
        return (
            "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' "
            f"bin/test -C --verbose {test_files}"
        )
    elif repo_name == "django/django":
        fs = " ".join(_normalize_django_test_target(f) for f in test_files)
        return (
            "./tests/runtests.py --verbosity 2 "
            f"--settings=test_sqlite --parallel 1 {fs}"
        )
    elif repo_name == "sphinx-doc/sphinx":
        test_files = " ".join(test_files)
        return f"tox --current-env -epy39 -v -- {test_files}"
    elif repo_name == "mwaskom/seaborn":
        test_files = " ".join(test_files)
        return f"pytest --no-header -rA {test_files}"
    else:
        test_files = " ".join(test_files)
        return f"pytest -rA {test_files}"


def get_mini_test_cmd(repo_name: str, test_files: List[str]) -> str:
    """
    Minimize unrelated output while preserving useful failure information.
    """
    common_warnings = (
        "ignore::DeprecationWarning,"
        "ignore::PendingDeprecationWarning,"
        "ignore::UserWarning,"
        "ignore::SyntaxWarning"
    )
    common_pytest_flags = (
        "-q "
        "--tb=short "
        "--disable-warnings "
        "-W ignore::DeprecationWarning "
        "-W ignore::PendingDeprecationWarning "
        "-W ignore::UserWarning "
        "-W ignore::SyntaxWarning "
    )
    if repo_name == "sympy/sympy":
        test_files = " ".join(test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"bin/test -C {test_files}"
        )
    elif repo_name == "django/django":
        fs = " ".join(_normalize_django_test_target(f) for f in test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"./tests/runtests.py "
            f"--verbosity 1 "
            f"--settings=test_sqlite "
            f"--parallel 1 "
            f"{fs}"
        )
    elif repo_name == "sphinx-doc/sphinx":
        fs = " ".join(test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"TOX_PARALLEL_NO_SPINNER=1 "
            f"tox -q --current-env -epy39 -- "
            f"{common_pytest_flags} "
            f"{fs}"
        )
    elif repo_name == "astropy/astropy":
        fs = " ".join(test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"pytest {common_pytest_flags} "
            f"-W ignore::astropy.utils.iers.IERSStaleWarning "
            f"{fs}"
        )
    elif repo_name == "pytest-dev/pytest":
        fs = " ".join(test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"pytest {common_pytest_flags} "
            f"{fs}"
        )
    else:
        fs = " ".join(test_files)
        return (
            f"PYTHONWARNINGS='{common_warnings}' "
            f"pytest --no-header {common_pytest_flags} "
            f"{fs}"
        )


def get_mini_display_test_cmd(repo_name: str, test_files: List[str]) -> str:
    """
    Minimize unrelated output while preserving useful failure information.
    """
    common_pytest_flags = (
        "-q "
        "--tb=short "
        "--disable-warnings "
    )
    if repo_name == "sympy/sympy":
        test_files = " ".join(test_files)
        return (
            f"bin/test -C {test_files}"
        )
    elif repo_name == "django/django":
        fs = " ".join(_normalize_django_test_target(f) for f in test_files)
        return (
            f"./tests/runtests.py "
            f"--verbosity 1 "
            f"--settings=test_sqlite "
            f"--parallel 1 "
            f"{fs}"
        )
    elif repo_name == "sphinx-doc/sphinx":
        fs = " ".join(test_files)
        return (
            f"TOX_PARALLEL_NO_SPINNER=1 "
            f"tox -q --current-env -epy39 -- "
            f"{common_pytest_flags} "
            f"{fs}"
        )
    elif repo_name == "astropy/astropy":
        fs = " ".join(test_files)
        return (
            f"pytest {common_pytest_flags} "
            f"{fs}"
        )
    elif repo_name == "pytest-dev/pytest":
        fs = " ".join(test_files)
        return (
            f"pytest {common_pytest_flags} "
            f"{fs}"
        )
    else:
        fs = " ".join(test_files)
        return (
            f"pytest --no-header {common_pytest_flags} "
            f"{fs}"
        )


class DockerContainer:
    RIPGREP_DEB_NAME = "ripgrep_15.1.0-1_amd64.deb"

    def __init__(
            self,
            instance_id: str,
            repo_name: str,
            run_name: str,
            commit: str,
            repo_root: str = "/testbed",
            conda_env: str = "testbed",
            logger: logging.Logger = None
    ) -> None:
        self.instance_id = instance_id
        self.repo_name = repo_name
        self.commit = commit
        self.repo_root = repo_root
        self.conda_env = conda_env
        self.run_name = run_name
        self.logger = logger

        self._code_test_patch_eval_cache = {}
        self._code_patch_eval_cache = {}
        self._test_patch_eval_cache = {}
        self._test_patch_against_code_patch_eval_cache = {}
        self.project_root = Path(__file__).resolve().parent.parent
        self.ripgrep_deb_path = self.project_root / "resources" / self.RIPGREP_DEB_NAME

        image_name = f"""swebench/sweb.eval.x86_64.{instance_id.replace("__", "_1776_")}:latest"""
        self.client = docker.from_env()
        container_name = f"swe_{run_name}_{instance_id}"

        if self.logger:
            self.logger.info(f"=== Start container: {container_name}, image: {image_name} ===")
        try:
            old_container = self.client.containers.get(container_name)
            old_container.stop()
            old_container.remove(force=True)
        except:
            pass

        self.container = self.client.containers.run(
            image_name,
            name=container_name,
            command="sleep infinity",
            detach=True,
            working_dir=self.repo_root,
            nano_cpus=int(1 * (10 ** 9)),
            mem_limit="1g",
        )
        self._install_env()
        # self._install_repo()

    def _copy_ripgrep(self) -> None:
        if not self.ripgrep_deb_path.exists():
            raise FileNotFoundError(f"Ripgrep package not found: {self.ripgrep_deb_path}")

        remote_path = f"/tmp/{self.RIPGREP_DEB_NAME}"
        with self.ripgrep_deb_path.open("rb") as f:
            self.write_file_to_container(remote_path=remote_path, content=f.read())

    def _install_env(self):
        for _ in range(5):
            self._copy_ripgrep()
            ret_code, _, _ = self.run(
                f"dpkg -s ripgrep >/dev/null 2>&1 || dpkg -i /tmp/{self.RIPGREP_DEB_NAME}\n",
                timeout=300
            )
            if ret_code == 0:
                return True
            else:
                time.sleep(1)
        raise Exception("Install env failed after retrying 5 times.")

    def write_file_to_container(self, remote_path: str, content: Union[str, bytes]) -> bool:
        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            encoded_content = content.encode("utf-8") if isinstance(content, str) else content
            tarinfo = tarfile.TarInfo(name=os.path.basename(remote_path))
            tarinfo.size = len(encoded_content)
            tarinfo.mtime = int(time.time())
            tar.addfile(tarinfo, io.BytesIO(encoded_content))

        tar_stream.seek(0)
        remote_dir = os.path.dirname(remote_path)
        return self.container.put_archive(remote_dir, tar_stream)

    def read_file_from_container(self, remote_path: str) -> str:
        try:
            bits, _ = self.container.get_archive(remote_path)
            file_obj = io.BytesIO(b"".join(bits))
            file_obj.seek(0)

            with tarfile.open(fileobj=file_obj) as tar:
                members = tar.getmembers()
                target = None

                normalized_remote = remote_path.lstrip("/")
                for m in members:
                    name = m.name.lstrip("./").lstrip("/")
                    if name == normalized_remote or name.endswith(normalized_remote):
                        target = m
                        break

                if target is None:
                    base = os.path.basename(remote_path)
                    for m in members:
                        if os.path.basename(m.name) == base:
                            target = m
                            break

                if target is None:
                    raise FileNotFoundError(
                        f"Could not find {remote_path} in archive members: {[m.name for m in members]}")

                f = tar.extractfile(target)
                if f is None:
                    raise FileNotFoundError(f"Archive member is not a regular file: {target.name}")

                return f.read().decode("utf-8")

        except Exception as e:
            if self.logger:
                self.logger.exception(f"Read file failed: {remote_path}")
            else:
                print(f"Read file failed: {remote_path}, err: {e}")
            return ""

    def _install_repo(self) -> Tuple[int, str, str]:
        ret_code, stdout, stderr = -1, "", "Retry 5 times still failed."
        for _ in range(5):
            if self.repo_name == "astropy/astropy":
                cmd = (
                    'echo "setuptools<=68.0.0" > /tmp/c.txt && '
                    'PIP_CONSTRAINT=/tmp/c.txt pip install -e .[test] --default-timeout=300'
                )
            elif self.repo_name == "sphinx-doc/sphinx":
                cmd = "python -m pip install -e .[test] --default-timeout=300"
            elif self.repo_name == "scikit-learn/scikit-learn":
                cmd = "python -m pip install -v --no-use-pep517 --no-build-isolation -e . --default-timeout=300"
            else:
                cmd = "python -m pip install -e . --default-timeout=300"

            ret_code, stdout, stderr = self.run(command=cmd)
            if ret_code == 0:
                return ret_code, stdout, stderr
            else:
                if self.logger:
                    self.logger.warning(
                        f"=== Install repo failed ===\n{stdout}\n---\n{stderr}\n>>> Retry after 1 seconds\n====================")
                time.sleep(1)
        return ret_code, stdout, stderr

    def repo_relative_path(self, remote_path: str) -> str:
        """
        Convert an absolute container path under repo_root to a git-relative path.

        Example:
            /testbed/pkg/a.py -> pkg/a.py
        """
        if not remote_path:
            return ""

        remote_path = os.path.normpath(remote_path)
        repo_root = os.path.normpath(self.repo_root)

        if remote_path == repo_root:
            return "."

        if remote_path.startswith(repo_root + os.sep):
            return remote_path[len(repo_root) + 1:]

        return remote_path.lstrip(os.sep)

    def read_file_from_git_head(self, remote_path: str) -> Tuple[bool, str]:
        """
        Read a file from HEAD without modifying the working tree or index.

        Returns:
            (True, content) if the file exists in HEAD.
            (False, "") if the file does not exist in HEAD or git show fails.
        """
        rel_path = self.repo_relative_path(remote_path)
        if not rel_path or rel_path == ".":
            return False, ""

        rev_path = f"HEAD:{rel_path}"
        command = (
            f"git -C {shlex.quote(self.repo_root)} "
            f"show {shlex.quote(rev_path)}"
        )

        ret_code, stdout, stderr = self.run(command=command)
        if ret_code != 0:
            return False, ""

        return True, stdout

    def repo_state_signature(self) -> Tuple[int, str, str]:
        """
        Return a read-only signature of the current repo state.

        This is used to verify guard/context extraction did not mutate either:
        - working tree
        - index / staged state

        It intentionally does not restore anything. Restoring with reset/stash
        would be dangerous because the coding agent's current state must be
        preserved exactly.
        """
        command = (
            "git status --porcelain=v1 -z && "
            "printf '\\n<UNSTAGED_DIFF>\\n' && "
            "git diff --no-ext-diff --binary && "
            "printf '\\n<STAGED_DIFF>\\n' && "
            "git diff --cached --no-ext-diff --binary"
        )
        return self.run(command=command)

    def run(self, command: str, timeout: float = 0) -> Tuple[int, str, str]:
        """
        Run the command in a SWE container
        """

        try:
            command_script = f"""\
{{
source /opt/miniconda3/bin/activate
conda activate {self.conda_env}
cd {self.repo_root}

export NO_COLOR=1
export PAGER=cat
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONIOENCODING=utf-8

}} > /dev/null 2>&1

{command}
"""
            script_name = f"run_{uuid.uuid4().hex}.sh"
            script_path = f"/tmp/{script_name}"
            self.write_file_to_container(remote_path=script_path, content=command_script)

            timeout_script = ""
            if timeout and timeout > 0:
                timeout_script = f"timeout -k 1 {timeout}s "
            full_cmd = f"{timeout_script} /bin/bash {script_path}"

            exec_result = self.container.exec_run(full_cmd, demux=True, user="root")
            exit_code = exec_result.exit_code
            stdout = exec_result.output[0].decode("utf-8", errors="ignore") if exec_result.output[0] else ""
            stderr = exec_result.output[1].decode("utf-8", errors="ignore") if exec_result.output[1] else ""
            return exit_code, stdout, stderr
        except Exception as e:
            return -1, "", str(e)

    def close(self):
        if self.container:
            try:
                self.container.stop(timeout=1)
                self.container.remove(force=True)
            except Exception:
                pass

    def clean_patch(self, patch: str) -> Tuple[int, str, str]:
        """
        Reset modifications for files involved in the given patch.

        Typical usage:
            - extract_code_patch() has already been called, so current changes are staged.
            - This method removes both staged and working-tree changes for files touched by patch.
            - Newly-created files in the patch are removed via git clean.
        """

        def _extract_patch_file_actions(p: str) -> Dict[str, str]:
            """
            Return mapping: path -> action

            action:
                "add"    : patch creates this file
                "delete" : patch deletes this file
                "modify" : patch modifies this file

            For cleaning:
                add    -> remove file from working tree/index
                delete -> restore from HEAD
                modify -> restore from HEAD
            """
            actions = {}

            current_old = None
            current_new = None
            saw_new_file_mode = False
            saw_deleted_file_mode = False
            saw_old_dev_null = False
            saw_new_dev_null = False

            def flush():
                nonlocal current_old, current_new
                nonlocal saw_new_file_mode, saw_deleted_file_mode
                nonlocal saw_old_dev_null, saw_new_dev_null

                if current_old is None and current_new is None:
                    return

                if saw_new_file_mode or saw_old_dev_null:
                    if current_new:
                        actions[current_new] = "add"
                elif saw_deleted_file_mode or saw_new_dev_null:
                    if current_old:
                        actions[current_old] = "delete"
                else:
                    path = current_new or current_old
                    if path:
                        actions[path] = "modify"

                current_old = None
                current_new = None
                saw_new_file_mode = False
                saw_deleted_file_mode = False
                saw_old_dev_null = False
                saw_new_dev_null = False

            for line in p.splitlines():
                m = re.match(r"^diff --git a/(.*?) b/(.*)$", line)
                if m:
                    flush()
                    current_old, current_new = m.group(1), m.group(2)
                    continue

                if line.startswith("new file mode "):
                    saw_new_file_mode = True
                    continue

                if line.startswith("deleted file mode "):
                    saw_deleted_file_mode = True
                    continue

                if line.startswith("--- "):
                    raw = line[len("--- "):].strip()
                    if raw == "/dev/null":
                        saw_old_dev_null = True
                    elif raw.startswith("a/"):
                        current_old = raw[2:]
                    else:
                        current_old = raw
                    continue

                if line.startswith("+++ "):
                    raw = line[len("+++ "):].strip()
                    if raw == "/dev/null":
                        saw_new_dev_null = True
                    elif raw.startswith("b/"):
                        current_new = raw[2:]
                    else:
                        current_new = raw
                    continue

            flush()
            return actions

        file_actions = _extract_patch_file_actions(patch)
        if not file_actions:
            return 0, "", ""

        added_files = sorted(
            path for path, action in file_actions.items()
            if action == "add"
        )
        restore_files = sorted(
            path for path, action in file_actions.items()
            if action != "add"
        )

        stdout_parts = []
        stderr_parts = []

        # 1. patch 新增的文件：clean 时必须删除，而不是 restore。
        # 用 rm -f，同时 git rm --cached --ignore-unmatch 清 index。
        if added_files:
            added_pathspec_file = f"/tmp/clean_patch_added_paths_{uuid.uuid4().hex}.txt"
            self.write_file_to_container(
                remote_path=added_pathspec_file,
                content="\n".join(added_files) + "\n",
            )

            added_paths = " ".join(shlex.quote(path) for path in added_files)

            command = (
                f"cd {shlex.quote(self.repo_root)} && "
                f"git rm --cached --ignore-unmatch "
                f"--pathspec-from-file={shlex.quote(added_pathspec_file)} && "
                f"rm -f -- {added_paths}"
            )
            ret_code, stdout, stderr = self.run(command=command)
            stdout_parts.append(stdout)
            stderr_parts.append(stderr)
            if ret_code != 0:
                return ret_code, "".join(stdout_parts), "".join(stderr_parts)

        # 2. patch 修改/删除的文件：恢复到 HEAD。
        if restore_files:
            restore_pathspec_file = f"/tmp/clean_patch_restore_paths_{uuid.uuid4().hex}.txt"
            self.write_file_to_container(
                remote_path=restore_pathspec_file,
                content="\n".join(restore_files) + "\n",
            )

            command = (
                f"cd {shlex.quote(self.repo_root)} && "
                f"git restore --source=HEAD --staged --worktree "
                f"--pathspec-from-file={shlex.quote(restore_pathspec_file)}"
            )
            ret_code, stdout, stderr = self.run(command=command)
            stdout_parts.append(stdout)
            stderr_parts.append(stderr)
            if ret_code != 0:
                return ret_code, "".join(stdout_parts), "".join(stderr_parts)

        return 0, "".join(stdout_parts), "".join(stderr_parts)
    def restore_patch(self, patch: str) -> Tuple[int, str, str]:
        """
        Apply the given patch and stage all changes.

        This is usually called after clean_patch(), to restore the repository
        back to the state represented by patch.
        """
        if not patch.strip():
            return 0, "", ""

        patch_file = f"/tmp/restore_patch_{uuid.uuid4().hex}.diff"
        self.write_file_to_container(remote_path=patch_file, content=patch)

        command = (
            f"cd {shlex.quote(self.repo_root)} && "
            f"git apply -v {shlex.quote(patch_file)} && "
            "git add ."
        )
        return self.run(command=command)

    def reset_repo(self) -> Tuple[int, str, str]:
        command = (
            f"cd {self.repo_root} && "
            "git restore --source=HEAD --staged --worktree -- '*.py' ':(glob)**/*.py' && "
            "git clean -fd -- '*.py' ':(glob)**/*.py'"
        )
        return self.run(command=command)

    def extract_code_patch(self) -> str:
        command = (
            "git add . && "
            "git --no-pager diff --cached --color=never "
            "-- ':(glob)**/*.py' ':(exclude,glob)**/test*/**' ':(exclude,glob)**/test*' "
            "> /tmp/code_patch.diff"
        )
        ret_code, _, _ = self.run(command=command)
        if ret_code != 0:
            return ""
        else:
            return self.read_file_from_container("/tmp/code_patch.diff")

    def extract_test_patch(self, test_files: List[str] = None) -> str:
        if test_files is None:
            pathspecs = "':(glob)**/test*/**/*.py' ':(glob)**/test*.py'"
        elif len(test_files) == 0:
            return ""
        else:
            pathspecs = " ".join(shlex.quote(test_file) for test_file in test_files)

        command = (
            "git add . && "
            "git --no-pager diff --cached --color=never "
            f"-- {pathspecs} "
            "> /tmp/test_patch.diff"
        )
        ret_code, _, _ = self.run(command=command)
        if ret_code != 0:
            return ""
        else:
            return self.read_file_from_container("/tmp/test_patch.diff")

    def diff_patch_states(
            self,
            base_patches: List[str],
            target_patches: List[str],
    ) -> Tuple[int, str, str, str]:
        """Return code/test diffs from one patched HEAD state to another.

        Temporary Git indexes are used so neither the working tree nor the
        repository's real index is modified. Each input patch is expected to
        describe a state relative to HEAD, as produced by ``extract_*_patch``.
        """
        token = uuid.uuid4().hex
        base_index = f"/tmp/patch_state_base_{token}.index"
        target_index = f"/tmp/patch_state_target_{token}.index"
        code_diff_file = f"/tmp/patch_state_code_diff_{token}.diff"
        test_diff_file = f"/tmp/patch_state_test_diff_{token}.diff"

        def write_patches(label: str, patches: List[str]) -> List[str]:
            paths = []
            for index, patch in enumerate(patches):
                if not patch.strip():
                    continue
                path = f"/tmp/patch_state_{label}_{token}_{index}.diff"
                self.write_file_to_container(remote_path=path, content=patch)
                paths.append(path)
            return paths

        base_patch_files = write_patches("base", base_patches)
        target_patch_files = write_patches("target", target_patches)

        base_env = f"GIT_INDEX_FILE={shlex.quote(base_index)}"
        target_env = f"GIT_INDEX_FILE={shlex.quote(target_index)}"
        commands = [
            f"{base_env} git read-tree HEAD",
            f"{target_env} git read-tree HEAD",
        ]
        commands.extend(
            f"{base_env} git apply --cached --whitespace=nowarn {shlex.quote(path)}"
            for path in base_patch_files
        )
        commands.extend(
            f"{target_env} git apply --cached --whitespace=nowarn {shlex.quote(path)}"
            for path in target_patch_files
        )
        commands.extend([
            f"base_tree=$({base_env} git write-tree)",
            f"target_tree=$({target_env} git write-tree)",
            (
                "git --no-pager diff --no-ext-diff --binary --color=never "
                '"$base_tree" "$target_tree" -- '
                "':(glob)**/*.py' ':(exclude,glob)**/test*/**' "
                "':(exclude,glob)**/test*' "
                f"> {shlex.quote(code_diff_file)}"
            ),
            (
                "git --no-pager diff --no-ext-diff --binary --color=never "
                '"$base_tree" "$target_tree" -- '
                "':(glob)**/test*/**/*.py' ':(glob)**/test*.py' "
                f"> {shlex.quote(test_diff_file)}"
            ),
        ])
        ret_code, _, stderr = self.run(command=" && ".join(commands))
        if ret_code != 0:
            return ret_code, "", "", stderr

        return (
            0,
            self.read_file_from_container(code_diff_file),
            self.read_file_from_container(test_diff_file),
            "",
        )

    def run_test_files(self, test_files: List[str], timeout: float = 300, mode: str = "official") -> Tuple[int, str, str]:
        if mode == "official":
            test_cmd = get_official_test_cmd(repo_name=self.repo_name, test_files=test_files)
        elif mode == "mini":
            test_cmd = get_mini_test_cmd(repo_name=self.repo_name, test_files=test_files)
        else:
            raise NotImplementedError
        return self.run(command=test_cmd, timeout=timeout)

    def run_tests(self, test_patch: str, timeout: float = 300, mode: str = "official") -> Tuple[int, str, str]:
        test_files = extract_test_files(test_patch)
        return self.run_test_files(test_files=test_files, timeout=timeout, mode=mode)

    def _build_patch_cache_key(self, mode: str, *patches: str) -> str:
        return hash_string(f"{mode}\n" + "\n<PATCH_SPLIT>\n".join(patches))

    def eval_patches(
            self,
            test_patch: str,
            test_files: List[str] = None,
            code_patch: str = "",
            mode: str = "official"
    ) -> Dict:
        cache_key = self._build_patch_cache_key(mode, code_patch, test_patch)
        if cache_key in self._code_test_patch_eval_cache:
            if self.logger:
                self.logger.info(f"=== Cache hit: eval_code_patch_test_patch {cache_key} ===")
            return self._code_test_patch_eval_cache[cache_key]

        ret_code, stdout, stderr = self.reset_repo()
        if ret_code != 0:
            result = {
                "succeed": False,
                "ret_code": -1,
                "stdout": stdout,
                "stderr": f"Repo reset failed: {stderr}"
            }
            self._code_test_patch_eval_cache[cache_key] = result
            return result

        if test_patch.strip() == "":
            result = {
                "succeed": False,
                "ret_code": -1,
                "stdout": "",
                "stderr": "Test patch cannot be empty",
            }
            self._code_test_patch_eval_cache[cache_key] = result
            return result

        if code_patch.strip() != "":
            self.write_file_to_container(remote_path="/tmp/code_patch.diff", content=code_patch)
            ret_code, _, _ = self.run("git apply -v /tmp/code_patch.diff")
            if ret_code != 0:
                result = {
                    "succeed": False,
                    "ret_code": -1,
                    "stdout": "",
                    "stderr": "Code patch apply failed."
                }
                self._code_test_patch_eval_cache[cache_key] = result
                return result

        self.write_file_to_container(remote_path="/tmp/test_patch.diff", content=test_patch)
        ret_code, _, _ = self.run("git apply -v /tmp/test_patch.diff")
        if ret_code != 0:
            result = {
                "succeed": False,
                "ret_code": -1,
                "stdout": "",
                "stderr": "Test patch apply failed."
            }
            self._code_test_patch_eval_cache[cache_key] = result
            return result

        if test_files is None:
            test_files = extract_test_files(test_patch)

        ret_code, stdout, stderr = self.run_test_files(
            test_files=test_files,
            timeout=300,
            mode=mode,
        )
        result = {
            "succeed": True,
            "ret_code": ret_code,
            "stdout": stdout,
            "stderr": stderr,
        }
        self._code_test_patch_eval_cache[cache_key] = result
        return result
