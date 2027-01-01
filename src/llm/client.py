from __future__ import annotations

from typing import Any
import logging

from openai import AsyncOpenAI

from src.shade.config import Config
from src.shade.errors import LLMError

LOG = logging.getLogger("shade")


def _sanitize_outgoing_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pass through only text Chat Completions messages.

    This is a software safeguard: images, audio, reasoning fields, and
    arbitrary extra keys cannot reach the request.
    """
    result: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role in {"system", "user"}:
            content = message.get("content")
            if not isinstance(content, str):
                raise LLMError(f"Message with role {role} must have a string content")
            result.append({"role": role, "content": content})
        elif role == "assistant":
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise LLMError("Assistant reply must be text")
            item: dict[str, Any] = {"role": "assistant", "content": content}
            tool_calls = message.get("tool_calls")
            if tool_calls:
                clean_calls: list[dict[str, Any]] = []
                for call in tool_calls:
                    if call.get("type") != "function":
                        raise LLMError("Only function tool calls are allowed")
                    function = call.get("function") or {}
                    name = function.get("name")
                    arguments = function.get("arguments")
                    if not isinstance(name, str) or not isinstance(arguments, str):
                        raise LLMError("Invalid tool call description")
                    clean_calls.append(
                        {
                            "id": str(call.get("id") or ""),
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
                item["tool_calls"] = clean_calls
            result.append(item)
        elif role == "tool":
            content = message.get("content")
            call_id = message.get("tool_call_id")
            if not isinstance(content, str) or not isinstance(call_id, str):
                raise LLMError("Invalid tool result")
            result.append({"role": "tool", "tool_call_id": call_id, "content": content})
        else:
            raise LLMError(f"Invalid message role: {role!r}")
    return result


class LLMClient:
    def __init__(self, config: Config) -> None:
        self._model = config.deepseek_model
        self._max_tokens = config.deepseek_max_tokens
        self._client = AsyncOpenAI(
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            timeout=config.deepseek_timeout,
            max_retries=config.deepseek_max_retries,
        )

    async def close(self) -> None:
        await self._client.close()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        clean_messages = _sanitize_outgoing_messages(messages)
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
            # Use "none" for the final call after the round limit is reached:
            # tool schemas stay in the prefix, but no tool can be called now.
            kwargs["tool_choice"] = tool_choice
        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens
        # Disable the provider-side reasoning mode explicitly for every request.
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=clean_messages,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - log and re-raise without secrets
            raise LLMError(f"DeepSeek API error: {type(exc).__name__}: {exc}") from exc

        if not response.choices:
            raise LLMError("DeepSeek API returned a response without choices")
        choice_message = response.choices[0].message

        # If the selected model still enabled reasoning, do not use or store it:
        # this signals a wrong model configuration.
        reasoning = getattr(choice_message, "reasoning_content", None)
        if not reasoning:
            # Some SDK versions keep unknown fields only in model_extra.
            extra = getattr(choice_message, "model_extra", None)
            if isinstance(extra, dict):
                reasoning = extra.get("reasoning_content")
        if reasoning:
            raise LLMError(
                "The model returned reasoning_content. Choose a non-reasoning model "
                "or disable reasoning in its settings at the provider."
            )

        content = choice_message.content
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise LLMError("DeepSeek API returned non-text content")
        assistant: dict[str, Any] = {"role": "assistant", "content": content}

        raw_calls = getattr(choice_message, "tool_calls", None) or []
        calls: list[dict[str, Any]] = []
        for call in raw_calls:
            call_type = getattr(call, "type", None)
            if call_type != "function":
                raise LLMError(f"DeepSeek API returned an unsupported call type: {call_type!r}")
            function = getattr(call, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            if not isinstance(name, str) or not isinstance(arguments, str):
                raise LLMError("DeepSeek API returned an invalid function call")
            calls.append(
                {
                    "id": str(getattr(call, "id", "") or ""),
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        if calls:
            assistant["tool_calls"] = calls

        usage = getattr(response, "usage", None)
        if usage is not None:
            LOG.debug(
                "LLM usage: prompt=%s completion=%s cached=%s",
                getattr(usage, "prompt_tokens", None),
                getattr(usage, "completion_tokens", None),
                getattr(usage, "prompt_cache_hit_tokens", None),
            )
        return assistant
