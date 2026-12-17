"""Amazon Ergo's tokenizer and chat format for tinker-cookbook.

Ergo frames a chat with control tokens, ``Label<ctrl0>...<ctrl100>`` turns joined
by newlines, and its serving tokenizer never produces one from text. This
follows SGLang's Ergo chat encoder token for token.
"""

from __future__ import annotations

import json
from functools import cache

import tinker
from tinker_cookbook.renderers.base import (
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    ToolCall,
    ToolSpec,
    UnparsedToolCall,
)

MODEL_NAME = "Amazon-FMR/Ergo-bf16"
RENDERER_NAME = "ergo"
_REVISION = "173c7520f36aca27fd694aeb5835c42b1a182827"
DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)
_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}
_OPEN, _REASONING_OPEN, _REASONING_CLOSE, _CALL_OPEN, _CALL_CLOSE, _CLOSE = (
    "<ctrl0>",
    "<ctrl1>",
    "<ctrl2>",
    "<ctrl3>",
    "<ctrl4>",
    "<ctrl100>",
)


@cache
def ergo_tokenizer():
    """Ergo's tokenizer, with its control tokens matched by id only."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    with open(hf_hub_download(MODEL_NAME, "tokenizer.json", revision=_REVISION)) as f:
        spec = json.load(f)
    # Text that spells a control token stays text, as on the server.
    spec["added_tokens"] = [t for t in spec["added_tokens"] if not t["special"]]
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(spec)),
        name_or_path=MODEL_NAME,
        clean_up_tokenization_spaces=False,
    )


def _split_content(message: Message) -> tuple[str, str]:
    """A message's reasoning and its text."""
    content = message.get("content") or ""
    if isinstance(content, str):
        return "", content
    reasoning, text = [], []
    for part in content:
        if part["type"] == "thinking":
            reasoning.append(part["thinking"])
        elif part["type"] == "text":
            text.append(part["text"])
        else:
            raise ValueError(f"Ergo supports text content only, got {part['type']!r}")
    return "".join(reasoning), "".join(text)


def _tool_definition(tool: ToolSpec) -> dict:
    parameters = tool.get("parameters") or {}
    definition = {
        "type": parameters.get("type", "object"),
        "properties": {
            name: {"type": prop.get("type"), "description": prop.get("description")}
            for name, prop in (parameters.get("properties") or {}).items()
        },
    }
    if parameters.get("required"):
        definition["required"] = parameters["required"]
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": definition,
        },
    }


class ErgoRenderer(Renderer):
    """Ergo's chat format, with every turn's reasoning kept in history.

    Tool results must follow their assistant turn in the order of its calls;
    the format has no call id.
    """

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        ids = {
            name: tokenizer.convert_tokens_to_ids(name)
            for name in (
                _OPEN,
                _REASONING_OPEN,
                _REASONING_CLOSE,
                _CALL_OPEN,
                _CALL_CLOSE,
                _CLOSE,
            )
        }
        self._ids = ids

    @property
    def has_extension_property(self) -> bool:
        return True

    def get_stop_sequences(self) -> list[int]:
        return [self._ids[_CLOSE]]

    def _text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _with_system(self, messages: list[Message]) -> list[Message]:
        if any(message["role"] in ("system", "developer") for message in messages):
            return messages
        return [Message(role="system", content=DEFAULT_SYSTEM_PROMPT), *messages]

    def build_generation_prompt(self, messages, role="assistant", prefill=None):
        return super().build_generation_prompt(
            self._with_system(messages), role, prefill
        )

    def build_supervised_example(self, messages, *args, **kwargs):
        return super().build_supervised_example(
            self._with_system(messages), *args, **kwargs
        )

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        definitions = json.dumps(
            [_tool_definition(tool) for tool in tools], ensure_ascii=False, indent=2
        )
        return [
            Message(
                role="system",
                content=(system_prompt or DEFAULT_SYSTEM_PROMPT)
                + f"\nThe tool definition is:\n\n```json\n{definitions}\n```",
            )
        ]

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        role = message["role"]
        if role not in _LABELS:
            raise ValueError(f"Unsupported Ergo chat role: {role!r}")
        header = (self._text("\n") if ctx.idx else []) + self._text(_LABELS[role])
        header.append(self._ids[_OPEN])
        reasoning, text = _split_content(message)
        if role != "assistant":
            output = self._text(text)
        else:
            header.append(self._ids[_REASONING_OPEN])
            output = self._text(reasoning) + [self._ids[_REASONING_CLOSE]]
            output += self._text(text)
            for call in message.get("tool_calls") or []:
                payload = {
                    "name": call.function.name,
                    "arguments": json.loads(call.function.arguments or "{}"),
                }
                output.append(self._ids[_CALL_OPEN])
                output += self._text(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                )
                output.append(self._ids[_CALL_CLOSE])
        output.append(self._ids[_CLOSE])
        return RenderedMessage(
            header=tinker.EncodedTextChunk(tokens=header),
            output=[tinker.EncodedTextChunk(tokens=output)],
        )

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        close = self._ids[_CLOSE]
        termination = ParseTermination.MALFORMED
        if close in response:
            response = response[: response.index(close)]
            termination = ParseTermination.STOP_SEQUENCE
        reasoning_close = self._ids[_REASONING_CLOSE]
        if reasoning_close in response:
            split = response.index(reasoning_close)
            reasoning, body = response[:split], response[split + 1 :]
        else:
            # The response ran out inside its reasoning block.
            reasoning, body, termination = response, [], ParseTermination.MALFORMED
        calls, unparsed, text = [], [], []
        while self._ids[_CALL_OPEN] in body:
            start = body.index(self._ids[_CALL_OPEN])
            text += body[:start]
            body = body[start + 1 :]
            end = (
                body.index(self._ids[_CALL_CLOSE])
                if self._ids[_CALL_CLOSE] in body
                else len(body)
            )
            raw, body = self.tokenizer.decode(body[:end]), body[end + 1 :]
            try:
                payload = json.loads(raw)
                calls.append(
                    ToolCall(
                        function=ToolCall.FunctionBody(
                            name=payload["name"],
                            arguments=json.dumps(payload.get("arguments") or {}),
                        )
                    )
                )
            except (ValueError, KeyError, TypeError) as error:
                unparsed.append(UnparsedToolCall(raw_text=raw, error=str(error)))
        text += body
        message = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": self.tokenizer.decode(reasoning)},
                {"type": "text", "text": self.tokenizer.decode(text)},
            ],
        )
        if calls:
            message["tool_calls"] = calls
        if unparsed:
            message["unparsed_tool_calls"] = unparsed
        return message, termination


def register() -> None:
    """Make Ergo's tokenizer and renderer available to tinker-cookbook by name."""
    from tinker_cookbook import renderers, tokenizer_utils

    tokenizer_utils.register_tokenizer(MODEL_NAME, ergo_tokenizer)
    renderers.register_renderer(
        RENDERER_NAME, lambda tokenizer, _image_processor: ErgoRenderer(tokenizer)
    )
