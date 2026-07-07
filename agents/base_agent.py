import copy
import json
import logging
from typing import Dict, List, Optional, Any, Set, Callable, Tuple
import os

from tools.base_tool import BaseTool
from utils.file_utils import create_or_clear_file
from utils.jsonl_utils import append_jsonl, write_jsonl
from utils.litellm_api import LiteLLMAPI


NO_TOOL_CALL_PROMPT = "Please continue by calling at least one tool."
REPEATED_TOOL_CALL_PROMPT = """\
Critical warning: You have called the exact same tool with the exact same arguments {count} consecutive times. Do not repeat this tool call again unless new information or changed arguments make it meaningfully different. Choose a different action or proceed to the next concrete step.
"""
DEFAULT_NO_TOOL_CALL_LIMIT = 20
DEFAULT_REPEATED_TOOL_CALL_NOTICE = 3
DEFAULT_REPEATED_TOOL_CALL_LIMIT = 20


class BaseAgent:
    def __init__(
            self,
            name: str,
            run_id: str,
            api: LiteLLMAPI,
            tools: Optional[List[BaseTool]],
            result_dir: str,
            config: Dict,
            logger: logging.Logger,
            load_messages: bool = False,
    ):
        self.name = name
        self.run_id = run_id
        self.api = api
        self.tools = tools
        self.result_dir = result_dir
        self.config = config
        self.logger = logger
        self.step = 0

        self.tools_map = {tool.name: tool for tool in self.tools} if self.tools else {}
        self.tools_schema = [t.to_openai_schema() for t in self.tools] if self.tools else None
        self.messages = []
        self._tool_history_rewritten = False
        self.load_messages = load_messages
        self.loaded_message_snapshot = False
        self._no_tool_call_count = 0
        self._last_tool_call_signature = None
        self._repeated_tool_call_count = 0
        self._allow_analysis = False

        assert config.__contains__(self.name), f"Config for agent: {self.name} does not exists."

        self.api_args = config[self.name]["api_args"]

        # Max tool interaction steps
        self.max_steps = config[self.name].get("max_steps", 1)

        # Whether keep tool reasoning content, for deepseek-v4
        self.keep_tool_reasoning = config[self.name].get("keep_tool_reasoning", False)
        self.keep_content_reasoning = config[self.name].get("keep_content_reasoning", False)
        self.reasoning_content_key = config[self.name].get("reasoning_content_key", "reasoning_content")

        self.compress_trigger_tokens = config[self.name].get("compress_trigger_tokens", 0)
        self.no_tool_call_limit = config[self.name].get("no_tool_call_limit", DEFAULT_NO_TOOL_CALL_LIMIT)
        self.repeated_tool_call_notice = config[self.name].get(
            "repeated_tool_call_notice",
            config[self.name].get("repeated_tool_call_limit", DEFAULT_REPEATED_TOOL_CALL_NOTICE),
        )
        self.repeated_tool_call_limit = config[self.name].get(
            "repeated_tool_call_limit",
            DEFAULT_REPEATED_TOOL_CALL_LIMIT,
        )
        self.save_messages_state = config[self.name].get(
            "save_messages_state",
            False,
        )

        self.save_dir = self.result_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.messages_file = os.path.join(self.save_dir, f"{self.name}.jsonl")
        self.messages_state_file = os.path.join(
            self.save_dir,
            f"{self.name}.messages_state.json",
        )
        if self.load_messages:
            self._load_message_history()
            if (
                    not self.save_messages_state
                    and os.path.exists(self.messages_state_file)
            ):
                os.remove(self.messages_state_file)
        else:
            create_or_clear_file(self.messages_file)
            if os.path.exists(self.messages_state_file):
                os.remove(self.messages_state_file)

    def _load_message_history(self) -> None:
        """Restore the latest conversation without truncating its audit log."""
        records = []
        if os.path.exists(self.messages_file):
            # A killed process can leave a partial final JSONL line.  Earlier
            # complete records are still valid recovery data.
            with open(self.messages_file, "r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        self.logger.warning(
                            f"Ignoring incomplete {self.name} JSONL record "
                            f"at line {line_number}."
                        )
                        break
                    if isinstance(record, dict):
                        records.append(record)

        state = None
        if os.path.exists(self.messages_state_file):
            try:
                with open(self.messages_state_file, "r", encoding="utf-8") as file:
                    candidate = json.load(file)
                current_jsonl_size = (
                    os.path.getsize(self.messages_file)
                    if os.path.exists(self.messages_file)
                    else 0
                )
                if (
                        isinstance(candidate, dict)
                        and isinstance(candidate.get("messages"), list)
                        and candidate.get("jsonl_size") == current_jsonl_size
                ):
                    state = candidate
            except (OSError, json.JSONDecodeError):
                self.logger.warning(
                    f"Could not load {self.name} message state; falling back "
                    "to the JSONL audit log."
                )

        if state is not None:
            self.messages = state["messages"]
            self.step = int(state.get("next_step", 0))
            self.loaded_message_snapshot = True
            self._no_tool_call_count = int(state.get("no_tool_call_count", 0))
            signature = state.get("last_tool_call_signature")
            if isinstance(signature, list) and len(signature) == 2:
                self._last_tool_call_signature = tuple(signature)
            self._repeated_tool_call_count = int(
                state.get("repeated_tool_call_count", 0)
            )
            self._allow_analysis = bool(state.get("allow_analysis", False))
        else:
            self.messages = [
                record["message"]
                for record in records
                if isinstance(record.get("message"), dict)
            ]
            logged_steps = [
                record.get("step")
                for record in records
                if isinstance(record.get("step"), int)
            ]
            self.step = max(logged_steps, default=-1) + 1

        if self._trim_incomplete_tool_tail():
            self.loaded_message_snapshot = False
        if self.messages:
            self.logger.info(
                f"Loaded {len(self.messages)} messages for {self.name}; "
                f"continuing at step {self.step}."
            )

    def _trim_incomplete_tool_tail(self) -> bool:
        """Drop tool calls which have no logged result after an interruption."""
        last_assistant = None
        for index in range(len(self.messages) - 1, -1, -1):
            if self.messages[index].get("role") == "assistant":
                last_assistant = index
                break
        if last_assistant is None:
            return False

        assistant = self.messages[last_assistant]
        tool_calls = assistant.get("tool_calls")
        if not tool_calls:
            return False
        answered_ids = {
            message.get("tool_call_id")
            for message in self.messages[last_assistant + 1:]
            if message.get("role") == "tool"
        }
        answered_calls = [
            call for call in tool_calls if call.get("id") in answered_ids
        ]
        if answered_calls:
            assistant["tool_calls"] = answered_calls
        else:
            assistant.pop("tool_calls", None)
        return len(answered_calls) != len(tool_calls)

    def _save_message_state(self, next_step: Optional[int] = None) -> None:
        if not self.save_messages_state:
            return
        state = {
            "next_step": self.step + 1 if next_step is None else next_step,
            "messages": self.messages,
            "jsonl_size": (
                os.path.getsize(self.messages_file)
                if os.path.exists(self.messages_file)
                else 0
            ),
            "no_tool_call_count": self._no_tool_call_count,
            "last_tool_call_signature": self._last_tool_call_signature,
            "repeated_tool_call_count": self._repeated_tool_call_count,
            "allow_analysis": self._allow_analysis,
        }
        temporary_file = self.messages_state_file + ".tmp"
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False)
        os.replace(temporary_file, self.messages_state_file)

    def rebuild_runtime_state_from_messages(self) -> None:
        """Best-effort reconstruction for logs created before state snapshots."""
        messages = self.messages
        if os.path.exists(self.messages_file):
            audit_messages = []
            with open(self.messages_file, "r", encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    message = record.get("message") if isinstance(record, dict) else None
                    if isinstance(message, dict):
                        audit_messages.append(message)
            if audit_messages:
                messages = audit_messages
        self._no_tool_call_count = sum(
            message.get("role") == "user"
            and message.get("content") == NO_TOOL_CALL_PROMPT
            for message in messages
        )
        signatures = []
        seen_call_ids = set()
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for tool_call in message.get("tool_calls") or []:
                call_id = tool_call.get("id")
                if call_id and call_id in seen_call_ids:
                    continue
                if call_id:
                    seen_call_ids.add(call_id)
                function = tool_call.get("function") or {}
                tool_name = function.get("name")
                if tool_name not in self.tools_map:
                    continue
                arguments = function.get("arguments", "{}")
                try:
                    args = json.loads(arguments)
                except (TypeError, json.JSONDecodeError):
                    continue
                signatures.append(self._build_tool_call_signature(tool_name, args))
        if signatures:
            self._last_tool_call_signature = signatures[-1]
            self._repeated_tool_call_count = 1
            for signature in reversed(signatures[:-1]):
                if signature != self._last_tool_call_signature:
                    break
                self._repeated_tool_call_count += 1
        else:
            self._last_tool_call_signature = None
            self._repeated_tool_call_count = 0
        self._allow_analysis = False

    def truncate_history_after_tool(
            self,
            step: int,
            tool_name: str,
            tool_index: int,
    ) -> bool:
        """Make a completed tool result the durable end of conversation history."""
        records = []
        if not os.path.exists(self.messages_file):
            return False
        with open(self.messages_file, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if isinstance(record, dict):
                    records.append(record)

        target_call_id = None
        target_record_index = None
        for record_index, record in enumerate(records):
            if record.get("step") != step:
                continue
            message = record.get("message") or {}
            if message.get("role") == "assistant":
                tool_calls = message.get("tool_calls") or []
                if tool_index < len(tool_calls):
                    candidate = tool_calls[tool_index]
                    if candidate.get("function", {}).get("name") == tool_name:
                        target_call_id = candidate.get("id")
                if target_call_id is None:
                    matching_calls = [
                        call for call in tool_calls
                        if call.get("function", {}).get("name") == tool_name
                    ]
                    if len(matching_calls) == 1:
                        target_call_id = matching_calls[0].get("id")
            elif (
                    target_call_id is not None
                    and message.get("role") == "tool"
                    and message.get("tool_call_id") == target_call_id
            ):
                target_record_index = record_index
                break

        if target_record_index is None:
            return False

        retained_records = records[:target_record_index + 1]
        write_jsonl(self.messages_file, retained_records)
        # A summary writes a fresh canonical system/user pair to the audit
        # log.  Earlier records remain useful for auditing but are no longer
        # part of the model conversation.
        conversation_start = 0
        for record_index, record in enumerate(retained_records):
            if (
                    record.get("iteration_status") == "summary"
                    and record.get("role") == "system"
            ):
                conversation_start = record_index
        self.messages = [
            record["message"]
            for record in retained_records[conversation_start:]
            if isinstance(record.get("message"), dict)
        ]
        self.step = step + 1
        self._save_message_state(next_step=self.step)
        return True

    def history_through_tool(
            self,
            step: int,
            tool_name: str,
            tool_index: int,
    ) -> Optional[List[Dict[str, Any]]]:
        """Return the canonical conversation through one completed tool."""
        if not os.path.exists(self.messages_file):
            return None
        records = []
        with open(self.messages_file, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if isinstance(record, dict):
                    records.append(record)

        target_call_id = None
        target_record_index = None
        for record_index, record in enumerate(records):
            if record.get("step") != step:
                continue
            message = record.get("message") or {}
            if message.get("role") == "assistant":
                tool_calls = message.get("tool_calls") or []
                if tool_index < len(tool_calls):
                    candidate = tool_calls[tool_index]
                    if candidate.get("function", {}).get("name") == tool_name:
                        target_call_id = candidate.get("id")
                if target_call_id is None:
                    matching_calls = [
                        call for call in tool_calls
                        if call.get("function", {}).get("name") == tool_name
                    ]
                    if len(matching_calls) == 1:
                        target_call_id = matching_calls[0].get("id")
            elif (
                    target_call_id is not None
                    and message.get("role") == "tool"
                    and message.get("tool_call_id") == target_call_id
            ):
                target_record_index = record_index
                break
        if target_record_index is None:
            return None

        retained_records = records[:target_record_index + 1]
        conversation_start = 0
        for record_index, record in enumerate(retained_records):
            if (
                    record.get("iteration_status") == "summary"
                    and record.get("role") == "system"
            ):
                conversation_start = record_index
        return [
            copy.deepcopy(record["message"])
            for record in retained_records[conversation_start:]
            if isinstance(record.get("message"), dict)
        ]

    @staticmethod
    def _normalize_tool_args(args: Any) -> str:
        return json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def _build_tool_call_signature(self, tool_name: str, args: Any) -> Tuple[str, str]:
        return tool_name, self._normalize_tool_args(args)

    def _build_repeated_tool_call_message(self, tool_name: str, args: Any, count: int) -> str:
        return (
            REPEATED_TOOL_CALL_PROMPT.format(count=count)
            + "\n"
            + f'Tool: "{tool_name}"\n'
            + f"Arguments: {self._normalize_tool_args(args)}"
        )

    def _build_assistant_message(self, response_dict: Dict[str, Any]) -> Dict[str, Any]:
        content = response_dict["content"]
        tool_calls = response_dict["tool_calls"]
        reasoning_content = response_dict[self.reasoning_content_key]

        assistant_msg = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        keep_reasoning = (
            (tool_calls and self.keep_tool_reasoning) or
            (not tool_calls and self.keep_content_reasoning)
        )
        if keep_reasoning:
            if reasoning_content is not None:
                assistant_msg[self.reasoning_content_key] = reasoning_content

        return assistant_msg

    def _append_message(
            self,
            iteration_status: str,
            role: str,
            message: Dict,
            metadata: Dict = None
    ) -> None:
        data = {
            "step": self.step,
            "iteration_status": iteration_status,
            "role": role,
            "message": message
        }
        if metadata:
            data.update(metadata)
        append_jsonl(self.messages_file, data)
        self._save_message_state()

    def set_system(self, system_prompt: str) -> None:
        self.messages = [{"role": "system", "content": system_prompt}]
        self._append_message(
            iteration_status="call",
            role="system",
            message=self.messages[-1]
        )

    def append_user(self, user_prompt: str) -> None:
        self.messages.append({"role": "user", "content": user_prompt})
        self._append_message(
            iteration_status="call",
            role="user",
            message=self.messages[-1]
        )

    def mark_tool_history_rewritten(self) -> None:
        self._tool_history_rewritten = True

    def _after_tool_message_appended(
            self,
            tool_name: str,
            tool_index: int,
            tool_call_id: str,
    ) -> None:
        pass

    def _after_tool_batch_completed(self) -> None:
        pass

    def _summary(self) -> None:
        summary_prompt = """\
Summarize the previous conversation so the context can be restored later.

Requirements:
- Do not call any tools.
- Output only the summary in markdown format.
- Keep only information useful for future turns.
- Remove small talk, repetition, and irrelevant details.
- Preserve key facts, decisions, constraints, user preferences, and unfinished tasks.
- If a section has no information, write "None".

Structure:

1. Current Goal
2. Key Context
3. Decisions / Completed Work
4. User Preferences and Constraints
5. Open Tasks / Next Steps
6. Reusable Text, Code, or Parameters
"""
        self.messages.append({"role": "user", "content": summary_prompt})
        self._append_message(
            iteration_status="summary",
            role="user",
            message=self.messages[-1],
        )

        res = self.api.chat(
            messages=self.messages,
            reasoning_content_key=self.reasoning_content_key,
            **self.api_args,
        )
        if not res.get("succeed", True):
            raise RuntimeError(f"API call failed: {res}")

        content = res["content"]
        usage = res["usage"]

        assistant_msg = {"role": "assistant", "content": content}
        self.messages.append(assistant_msg)
        self._append_message(
            iteration_status="summary",
            role="assistant",
            message=self.messages[-1],
            metadata={"usage": usage}
        )

        summary = content.strip()

        system = self.messages[0]
        user = self.messages[1]
        user["content"] = user["content"] + "\n\n\n" + f"<previous_conversation_summary>\n{summary}\n</previous_conversation_summary>"
        self.messages = [system, user]
        self._append_message(
            iteration_status="summary",
            role="system",
            message=self.messages[0]
        )
        self._append_message(
            iteration_status="summary",
            role="user",
            message=self.messages[1]
        )

    def _run(
            self,
            finish_tool_names: Set[str],
            before_tool_call_callback: Dict[str, Callable] = None,
            after_tool_call_callback: Dict[str, Callable] = None,
    ) -> Dict[str, Any]:
        if before_tool_call_callback is None:
            before_tool_call_callback = []
        if after_tool_call_callback is None:
            after_tool_call_callback = []

        finished = False
        finish_reason = None
        finish_tool_response = ""
        finish_tool_args = {}
        while not finished and self.step < self.max_steps:
            response_dict = self.api.chat(
                messages=self.messages,
                tools=self.tools_schema,
                reasoning_content_key=self.reasoning_content_key,
                **self.api_args,
            )

            # If trigger context length exceeded
            if not response_dict.get("succeed", True):
                if response_dict.get("reason", "") == "context_length_exceeded":
                    if self.messages[-1]["role"] in {"tool", "user"}:
                        last_user_or_tool = self.messages[-1]
                        last_assistant = self.messages[-2]
                        self.messages = self.messages[:-2]
                        self._summary()
                        self.messages.extend([
                            last_assistant,
                            last_user_or_tool,
                        ])
                        self._append_message(
                            iteration_status="summary",
                            role="assistant",
                            message=self.messages[-2],
                            metadata={"usage": {}}
                        )
                        self._append_message(
                            iteration_status="summary",
                            role=self.messages[-1]["role"],
                            message=self.messages[-1],
                        )
                    else:
                        raise ValueError("Unknown last role: {}".format(self.messages[-1]["role"]))
                else:
                    raise RuntimeError(f"API call failed: {response_dict}")
            else:
                tool_calls = response_dict["tool_calls"]
                assistant_msg = self._build_assistant_message(response_dict)
                usage = response_dict["usage"]
                self.messages.append(assistant_msg)
                self._append_message(
                    iteration_status="call",
                    role="assistant",
                    message=self.messages[-1],
                    metadata={"usage": usage, self.reasoning_content_key: response_dict[self.reasoning_content_key]},
                )

                compressed = False
                # Trigger prompt compress
                if 0 < self.compress_trigger_tokens <= usage.get("prompt_tokens", 0):
                    compressed = True
                    if not tool_calls:
                        # No tool call, just summarize the messages
                        self._summary()
                    else:
                        # Set the last assistant-tool message to the beginning of the new messages,
                        # and summarize the previous chat
                        last_assistant = self.messages[-1]
                        self.messages = self.messages[:-1]
                        self._summary()
                        self.messages.append(last_assistant)
                        self._append_message(
                            iteration_status="summary",
                            role="assistant",
                            message=self.messages[-1],
                            metadata={"usage": {}}
                        )

                if not tool_calls:
                    if self._allow_analysis:
                        self._allow_analysis = False
                        self.messages.append({
                            "role": "user",
                            "content": "The analysis has been recorded, now continue the task by calling tools."
                        })
                        self._append_message(
                            iteration_status="call",
                            role="user",
                            message=self.messages[-1]
                        )

                    elif not compressed:
                        self.logger.info("No tool call detected.")
                        self._no_tool_call_count += 1
                        self.messages.append({
                            "role": "user",
                            "content": NO_TOOL_CALL_PROMPT
                        })
                        self._append_message(
                            iteration_status="call",
                            role="user",
                            message=self.messages[-1]
                        )
                        if 0 < self.no_tool_call_limit <= self._no_tool_call_count:
                            self.logger.warning(
                                f"{self.name} reached no-tool-call limit: {self._no_tool_call_count}."
                            )
                            finish_reason = "no_tool_call_limit"
                            break
                else:
                    repeated_tool_call_prompt = None
                    history_rewritten = False
                    # Execute all the tools
                    user_prompt = ""
                    for ti, tc in enumerate(tool_calls):
                        tool_name = tc["function"]["name"]
                        func_args_str = tc["function"]["arguments"]
                        call_id = tc["id"]

                        tool = self.tools_map.get(tool_name)

                        if tool:
                            try:
                                args = json.loads(func_args_str)
                                tool_call_signature = self._build_tool_call_signature(tool_name, args)
                                if tool_call_signature == self._last_tool_call_signature:
                                    self._repeated_tool_call_count += 1
                                else:
                                    self._last_tool_call_signature = tool_call_signature
                                    self._repeated_tool_call_count = 1

                                if self.repeated_tool_call_limit > 0 and self._repeated_tool_call_count >= self.repeated_tool_call_limit:
                                    self.logger.warning(
                                        f'{self.name} reached repeated-tool-call limit: "{tool_name}" '
                                        f"with args: {func_args_str}; count={self._repeated_tool_call_count}."
                                    )
                                    finish_reason = "repeated_tool_call_limit"
                                    break

                                if self.repeated_tool_call_notice > 0 and self._repeated_tool_call_count >= self.repeated_tool_call_notice:
                                    repeated_tool_call_prompt = self._build_repeated_tool_call_message(
                                        tool_name=tool_name,
                                        args=args,
                                        count=self._repeated_tool_call_count,
                                    )
                                    self.logger.warning(
                                        f'{self.name} detected repeated tool call: "{tool_name}" '
                                        f"with args: {func_args_str}; count={self._repeated_tool_call_count}."
                                    )

                                # Before tool call callback
                                allowed, original_result, str_result = True, "", ""
                                if before_tool_call_callback.__contains__(tool_name):
                                    allowed, original_result, str_result = before_tool_call_callback[tool_name](ti, args)

                                if allowed:
                                    # Executing tool call
                                    self.logger.info(f"""Executing tool: "{tool_name}" with args: {func_args_str}""")
                                    succeed, original_result, str_result = tool.run(**args)
                                else:
                                    self.logger.info(f"""Executing tool: "{tool_name}" with args: {func_args_str} blocked, result: {str_result}""")
                                    succeed, original_result, str_result = False, original_result, str_result

                                # After tool call callback
                                if after_tool_call_callback.__contains__(tool_name):
                                    user_msg, succeed, original_result, str_result = after_tool_call_callback[tool_name](ti, args, succeed, original_result, str_result)
                                    user_prompt += user_msg

                                if self._tool_history_rewritten:
                                    self._tool_history_rewritten = False
                                    history_rewritten = True
                                    break

                                if succeed and tool_name in finish_tool_names:
                                    finished = True
                                    finish_reason = "tool_call"
                                    finish_tool_args = args
                                    finish_tool_response = str_result

                                tool_result_content = str(str_result)

                            except Exception as e:
                                error_msg = f"""Error: Tool "{tool_name}": {str(e)}"""
                                self.logger.error(error_msg)
                                tool_result_content = error_msg
                        else:
                            tool_result_content = f"""Error: Tool "{tool_name}" not found."""

                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": tool_result_content
                        })
                        self._append_message(
                            iteration_status="call",
                            role="tool",
                            message=self.messages[-1]
                        )
                        self._after_tool_message_appended(
                            tool_name=tool_name,
                            tool_index=ti,
                            tool_call_id=call_id,
                        )

                        if self._tool_history_rewritten:
                            self._tool_history_rewritten = False
                            history_rewritten = True
                            break

                        if finish_reason == "repeated_tool_call_limit":
                            break

                    if finish_reason == "repeated_tool_call_limit":
                        break

                    if not history_rewritten:
                        self._after_tool_batch_completed()
                        if self._tool_history_rewritten:
                            self._tool_history_rewritten = False
                            history_rewritten = True

                    if history_rewritten:
                        self._allow_analysis = True
                        self._save_message_state()
                        self.step += 1
                        continue

                    if repeated_tool_call_prompt and not finished:
                        self.messages.append({
                            "role": "user",
                            "content": repeated_tool_call_prompt
                        })
                        self._append_message(
                            iteration_status="call",
                            role="user",
                            message=self.messages[-1]
                        )

                    # Add user message
                    if user_prompt.strip() != "":
                        self.append_user(user_prompt)
                        self._allow_analysis = True
                        self._save_message_state()

                self.step += 1

        if finish_reason is None:
            self.logger.warning(f"{self.name} reached max loop steps without finishing.")
            finish_reason = "max_steps"

        return {
            "finish_reason": finish_reason,
            "finished": finished,
            "finish_tool_args": finish_tool_args,
            "finish_tool_response": finish_tool_response
        }

    def _call(
            self,
            iteration_status: str = "call",
    ) -> Dict[str, Any]:
        response_dict = self.api.chat(
            messages=self.messages,
            reasoning_content_key=self.reasoning_content_key,
            **self.api_args,
        )
        if not response_dict.get("succeed", True):
            raise RuntimeError(f"API call failed: {response_dict}")
        usage = response_dict["usage"]

        assistant_msg = self._build_assistant_message(response_dict)
        self.messages.append(assistant_msg)
        self._append_message(
            iteration_status=iteration_status,
            role="assistant",
            message=self.messages[-1],
            metadata={"usage": response_dict["usage"], self.reasoning_content_key: response_dict[self.reasoning_content_key]}
        )

        return {
            "content": response_dict["content"],
            self.reasoning_content_key: response_dict[self.reasoning_content_key],
            "usage": usage,
        }
