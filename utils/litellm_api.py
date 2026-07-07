import logging
import time
import json
from typing import List, Dict, Any, Optional

from litellm import completion


def format_tool_call_json(data: str) -> str:
    return json.dumps(json.loads(data), separators=(",", ":"))


def is_context_length_exceeded_error(error: Exception) -> bool:
    error_msg = str(error).lower()
    patterns = [
        "maximum context length",
        "context length",
        "context_length_exceeded",
        "too many tokens",
        "prompt is too long",
        "exceeds the context",
        "exceeded max tokens",
        "internalerror.algo.invalidparameter",
        "range of input length should be",
    ]
    return any(p in error_msg for p in patterns)


def append_suffix_to_user_content(content: Any, suffix: str) -> Any:
    if isinstance(content, str):
        return content + suffix

    if isinstance(content, list):
        new_content = []
        appended = False

        for block in content:
            if isinstance(block, dict):
                new_block = dict(block)
                if (
                    not appended
                    and new_block.get("type") == "text"
                    and isinstance(new_block.get("text"), str)
                ):
                    new_block["text"] = new_block["text"] + suffix
                    appended = True
                new_content.append(new_block)
            else:
                new_content.append(block)

        if not appended:
            new_content.append({"type": "text", "text": suffix})

        return new_content

    return str(content) + suffix


def response_usage_to_dict(usage: Any) -> Dict[str, Any]:
    if usage is None:
        return {}

    if isinstance(usage, dict):
        return usage

    if hasattr(usage, "to_dict"):
        return usage.to_dict()

    if hasattr(usage, "model_dump"):
        return usage.model_dump()

    try:
        return dict(usage)
    except Exception:
        return {}


def object_to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}

    if isinstance(obj, dict):
        return obj

    if hasattr(obj, "to_dict"):
        return obj.to_dict()

    if hasattr(obj, "model_dump"):
        return obj.model_dump()

    try:
        return dict(obj)
    except Exception:
        return {}


def get_message_attr(message: Any, key: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


def normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
    if not tool_calls:
        return []

    normalized = []

    for tc in tool_calls:
        tool_call = object_to_dict(tc)

        try:
            arguments = tool_call["function"]["arguments"]
            if isinstance(arguments, str) and arguments.strip():
                tool_call["function"]["arguments"] = format_tool_call_json(arguments)
        except Exception:
            pass

        normalized.append(tool_call)

    return normalized


def is_claude_model(model_name: str) -> bool:
    name = model_name.lower()
    return (
        "claude" in name
        or name.startswith("anthropic/")
        or name.startswith("bedrock/anthropic")
        or name.startswith("vertex_ai/claude")
    )


class LiteLLMAPI:
    def __init__(
        self,
        model_name: str,
        api_key: str = None,
        base_url: str = None,
        max_retries: int = 50,
        logger: logging.Logger = None,
        enable_prompt_cache: bool = True,
        prompt_cache_ttl: Optional[str] = None,
        fallback_to_injection_cache: bool = False,
        num_retries: int = 0,
    ):
        """
        enable_prompt_cache:
            Claude enable cache_control

        prompt_cache_ttl:
            None: default to ephemeral (5m)

        fallback_to_injection_cache:
            use LiteLLM cache_control_injection_points。
        """
        self.model_name = model_name
        self.api_key = api_key
        self.api_base = base_url
        self.max_retries = max_retries
        self.logger = logger or logging
        self.enable_prompt_cache = enable_prompt_cache
        self.prompt_cache_ttl = prompt_cache_ttl
        self.fallback_to_injection_cache = fallback_to_injection_cache
        self.num_retries = num_retries

    def _build_cache_control(self) -> Dict[str, Any]:
        cache_control = {"type": "ephemeral"}

        if self.prompt_cache_ttl is not None:
            cache_control["ttl"] = self.prompt_cache_ttl

        return cache_control

    def chat(
        self,
        messages: List[Dict[str, Any]],
        user_prompt_suffix: Optional[str] = None,
        reasoning_content_key: str = "reasoning_content",
        **create_args,
    ) -> Dict[str, Any]:
        """
            enable_prompt_cache=True / False
            prompt_cache_ttl=None / "1h"
            fallback_to_injection_cache=True / False
        """

        content = ""
        tool_calls = []
        usage = {}
        reasoning_content = None

        if user_prompt_suffix is not None:
            call_messages = []

            for m in messages:
                new_m = dict(m)

                if new_m.get("role") == "user":
                    new_m["content"] = append_suffix_to_user_content(
                        new_m.get("content", ""),
                        user_prompt_suffix,
                    )

                call_messages.append(new_m)
        else:
            call_messages = [dict(m) for m in messages]

        tool_choice = create_args.get("tool_choice", "auto")

        enable_prompt_cache = create_args.pop(
            "enable_prompt_cache",
            self.enable_prompt_cache,
        )
        prompt_cache_ttl = create_args.pop(
            "prompt_cache_ttl",
            self.prompt_cache_ttl,
        )
        fallback_to_injection_cache = create_args.pop(
            "fallback_to_injection_cache",
            self.fallback_to_injection_cache,
        )

        create_args.setdefault("num_retries", self.num_retries)

        if enable_prompt_cache and is_claude_model(self.model_name):
            cache_control = {"type": "ephemeral"}

            if prompt_cache_ttl is not None:
                cache_control["ttl"] = prompt_cache_ttl

            if fallback_to_injection_cache:
                # fallback to LiteLLM injection
                create_args["cache_control_injection_points"] = [
                    {"location": "message", "role": "system"},
                    {"location": "message", "role": "user"},
                ]
            else:
                # top-level cache_control
                create_args["cache_control"] = cache_control

        retries = 1
        succeed = False
        last_error = None

        while retries <= self.max_retries:
            try:
                response = completion(
                    model=self.model_name,
                    messages=call_messages,
                    api_key=self.api_key,
                    api_base=self.api_base,
                    timeout=300,
                    allowed_openai_params=["reasoning_effort"],
                    **create_args,
                )

                if self.logger:
                    self.logger.info(f"model response: {response}")

                message = response.choices[0].message

                content = get_message_attr(message, "content", None) or ""
                reasoning_content = get_message_attr(
                    message,
                    reasoning_content_key,
                    None,
                )

                usage = response_usage_to_dict(getattr(response, "usage", None))

                raw_tool_calls = get_message_attr(message, "tool_calls", None)
                tool_calls = normalize_tool_calls(raw_tool_calls)

                if (
                    (content == "" and tool_choice == "none")
                    or (len(tool_calls) == 0 and tool_choice == "required")
                    or (content == "" and len(tool_calls) == 0)
                ):
                    if self.logger:
                        self.logger.warning(
                            f">>> Tool calls and content check failed, retry...\n{message}"
                        )
                else:
                    succeed = True
                    break

            except Exception as e:
                last_error = e

                if is_context_length_exceeded_error(e):
                    return {
                        "succeed": False,
                        "reason": "context_length_exceeded",
                    }

                import traceback

                wait_seconds = retries

                if self.logger:
                    self.logger.error(
                        f"Call LiteLLM chat error:\n{traceback.format_exc()}"
                    )
                    self.logger.warning(
                        f"Call api error: {e}, retry {retries} after {wait_seconds} seconds ..."
                    )

                time.sleep(wait_seconds)

            retries += 1

        if not succeed:
            raise RuntimeError(
                f"LiteLLM API call failed after {retries - 1} retries. "
                f"Last error: {last_error}"
            )

        return {
            "succeed": True,
            "content": content,
            reasoning_content_key: reasoning_content,
            "tool_calls": tool_calls,
            "usage": usage,
        }
