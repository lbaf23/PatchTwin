import logging
from typing import List, Dict, Union, Any, Optional, Tuple
from openai import OpenAI, BadRequestError
import time
import json
import os


def format_tool_call_json(data: str) -> str:
    return json.dumps(json.loads(data), separators=(',', ':'))


def is_context_length_exceeded_error(error: Exception) -> bool:
    if not isinstance(error, BadRequestError):
        return False

    error_msg = str(error)
    return "maximum context length" in error_msg and "input_tokens" in error_msg


def get_first_user_message_index(messages: List[Dict[str, Any]]) -> Optional[int]:
    for i, message in enumerate(messages):
        if message.get("role") == "user":
            return i
    return None


def find_tool_interaction_spans(messages: List[Dict[str, Any]]) -> List[tuple]:
    spans = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            tool_calls = message["tool_calls"]
            expected_call_ids = [tool_call.get("id") for tool_call in tool_calls]
            expected_call_id_set = set(expected_call_ids)

            if len(expected_call_id_set) != len(expected_call_ids):
                i += 1
                continue

            j = i + 1
            tool_messages = []
            while j < len(messages) and messages[j].get("role") == "tool":
                tool_messages.append(messages[j])
                j += 1

            if len(tool_messages) != len(expected_call_ids):
                i += 1
                continue

            actual_call_ids = [tool_message.get("tool_call_id") for tool_message in tool_messages]
            if set(actual_call_ids) != expected_call_id_set:
                i += 1
                continue

            spans.append((i, j))
            i = j
            continue
        i += 1
    return spans


def is_valid_tool_message_sequence(messages: List[Dict[str, Any]]) -> bool:
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")

        if role == "tool":
            return False

        if role == "assistant" and message.get("tool_calls"):
            tool_calls = message["tool_calls"]
            expected_call_ids = [tool_call.get("id") for tool_call in tool_calls]
            expected_call_id_set = set(expected_call_ids)

            if len(expected_call_id_set) != len(expected_call_ids):
                return False

            tool_messages = messages[i + 1:i + 1 + len(expected_call_ids)]
            if len(tool_messages) != len(expected_call_ids):
                return False

            if any(tool_message.get("role") != "tool" for tool_message in tool_messages):
                return False

            actual_call_ids = [tool_message.get("tool_call_id") for tool_message in tool_messages]
            if set(actual_call_ids) != expected_call_id_set:
                return False

            i += 1 + len(expected_call_ids)
            continue

        i += 1

    return True


def compress_tool_call_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(messages) <= 2:
        return messages

    protected_indexes = set()
    if messages and messages[0].get("role") == "system":
        protected_indexes.add(0)

    first_user_index = get_first_user_message_index(messages)
    if first_user_index is not None:
        protected_indexes.add(first_user_index)

    spans = find_tool_interaction_spans(messages)
    removable_spans = []
    for start, end in spans:
        if any(i in protected_indexes for i in range(start, end)):
            continue
        removable_spans.append((start, end))

    if not removable_spans:
        return messages

    protected_messages = sum(end - start for start, end in removable_spans)
    target_removable_messages = max(1, protected_messages // 2)

    middle = (len(messages) - 1) / 2
    removable_spans.sort(
        key=lambda span: abs((((span[0] + span[1] - 1) / 2) - middle))
    )

    removed_indexes = set()
    removed_message_count = 0
    for start, end in removable_spans:
        for idx in range(start, end):
            removed_indexes.add(idx)
        removed_message_count += end - start
        if removed_message_count >= target_removable_messages:
            break

    compressed_messages = [
        message for idx, message in enumerate(messages)
        if idx not in removed_indexes
    ]

    if is_valid_tool_message_sequence(compressed_messages):
        return compressed_messages
    return messages


class OpenAIAPI:
    def __init__(
            self,
            model_name: str,
            base_url: str = None,
            api_key: str = None,
            max_retries: int = 50,
            logger: logging.Logger = None,
    ):
        self.model_name = model_name
        self.base_url = base_url if base_url else os.getenv("OPENAI_API_URL")
        self.api_key = api_key if api_key else os.getenv("OPENAI_API_KEY")

        if logger is None:
            logger = logging
        self.logger = logger

        self.max_retries = max_retries

        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def chat(
            self,
            messages: List,
            user_prompt_suffix: Optional[str] = None,
            reasoning_content_key: str = "reasoning_content",
            **create_args
    ) -> Dict:
        """

        tool_choice:

            1. default: "auto"

            2. must have tool call: "required"

            3. no tools: "none"

            4. only allowed tools:
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [
                    { "type": "function", "name": "get_weather" },
                    { "type": "function", "name": "search_docs" }
                ]
            }

        """

        content, tool_calls, usage = "", [], {}
        reasoning_content = None

        if user_prompt_suffix is not None:
            call_messages = []
            for m in messages:
                if m["role"] == "user":
                    call_messages.append({
                        "role": "user",
                        "content": m["content"] + user_prompt_suffix,
                    })
                else:
                    call_messages.append(m)
        else:
            call_messages = messages

        tool_choice = create_args.get("tool_choice", "auto")
        retries = 1
        succeed = False
        while retries <= self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=call_messages,
                    **create_args,
                )
                if self.logger:
                    self.logger.info(f"model response: {response}")

                message = response.choices[0].message
                content = getattr(message, "content", None)
                reasoning_content = getattr(message, reasoning_content_key, None)
                usage = response.usage.to_dict()
                tool_calls = []
                if message.tool_calls is not None:
                    tool_calls = [tc.to_dict() for tc in message.tool_calls]
                    # Format tool calls
                    for tool_call in tool_calls:
                        arguments = tool_call["function"]["arguments"]
                        arguments = format_tool_call_json(arguments)
                        tool_call["function"]["arguments"] = arguments

                if (content == "" and tool_choice == "none") or \
                        (len(tool_calls) == 0 and tool_choice == "required") or \
                        (content == "" and len(tool_calls) == 0):
                    self.logger.warning(f">>> Tool calls and content check failed, retry...\n{message}")
                else:
                    succeed = True
                    break

            except Exception as e:
                if is_context_length_exceeded_error(e):
                    # Compress
                    return {
                        "succeed": False,
                        "reason": "context_length_exceeded"
                    }
                else:
                    import traceback
                    self.logger.error(f"Call chat error:\n{traceback.format_exc()}")
                    self.logger.warning(f"Call api error: {e}, retry {retries} after 5 seconds ...")
                    time.sleep(5)

            retries += 1

        if not succeed:
            raise RuntimeError(f"API call failed after {retries} retries, exit.")

        return {
            "succeed": True,
            "content": content,
            reasoning_content_key: reasoning_content,
            "tool_calls": tool_calls,
            "usage": usage,
        }
