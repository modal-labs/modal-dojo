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
_CONTROLS = ("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>")
_OPEN, _REASONING_OPEN, _REASONING_CLOSE, _CALL_OPEN, _CALL_CLOSE, _CLOSE = _CONTROLS
_EOS = "<eos>"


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
    """A tool's schema as given, with ``type`` and ``properties`` filled in."""
    parameters = tool.get("parameters")
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, dict):
        raise ValueError(f"tool {tool['name']!r}: parameters must be a JSON object")
    if "type" not in parameters:
        parameters = {"type": "object", **parameters}
    if "properties" not in parameters:
        items = list(parameters.items())
        after_type = list(parameters).index("type") + 1
        parameters = dict(
            [*items[:after_type], ("properties", {}), *items[after_type:]]
        )
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": parameters,
        },
    }


def _tool_call(raw: str) -> ToolCall:
    """The call a ``<ctrl3>...<ctrl4>`` payload spells, or ValueError."""
    payload = json.loads(raw)
    name = payload.get("name") if isinstance(payload, dict) else None
    arguments = payload.get("arguments") if isinstance(payload, dict) else None
    if not (isinstance(name, str) and isinstance(arguments, dict)):
        raise ValueError("Ergo tool call needs a string name and object arguments")
    body = ToolCall.FunctionBody(
        name=name, arguments=json.dumps(arguments, ensure_ascii=False)
    )
    return ToolCall(function=body)


def _order_tool_results(messages: list[Message]) -> list[Message]:
    """Messages with each run of tool results in the order of its calls.

    The format pairs results with calls by position, so a run must answer
    every call of the assistant turn before it.
    """
    ordered, i = [], 0
    while i < len(messages):
        message, i = messages[i], i + 1
        if message["role"] in ("tool", "function"):
            raise ValueError("Ergo tool results must follow assistant tool calls")
        ordered.append(message)
        calls = list(message.get("tool_calls") or ())
        if message["role"] != "assistant" or not calls:
            continue
        start = i
        while i < len(messages) and messages[i]["role"] in ("tool", "function"):
            i += 1
        results = messages[start:i]
        if not results and i == len(messages):
            continue
        if len(results) != len(calls):
            raise ValueError(
                f"Ergo tool-result run requires {len(calls)} results; "
                f"got {len(results)}"
            )
        # tinker-cookbook writes a missing call id as "".
        result_ids = [result.get("tool_call_id") or None for result in results]
        if all(result_id is None for result_id in result_ids):
            ordered.extend(results)
            continue
        if None in result_ids:
            raise ValueError("Ergo tool-result run must provide/omit all tool_call_id")
        call_ids = [call.id or None for call in calls]
        if None in call_ids or len(set(call_ids)) != len(call_ids):
            raise ValueError("Ergo assistant tool calls must have unique ids")
        if len(set(result_ids)) != len(result_ids) or set(result_ids) != set(call_ids):
            raise ValueError(
                f"Ergo tool_call_id mismatch: {call_ids!r} vs {result_ids!r}"
            )
        by_id = dict(zip(result_ids, results, strict=True))
        ordered.extend(by_id[call_id] for call_id in call_ids)
    return ordered


class ErgoRenderer(Renderer):
    """Ergo's chat format, with every turn's reasoning kept in history.

    The format has no call id, so tool results are rendered in the order of
    the calls they answer.
    """

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self._ids = {
            name: tokenizer.convert_tokens_to_ids(name) for name in (*_CONTROLS, _EOS)
        }

    @property
    def has_extension_property(self) -> bool:
        return True

    def get_stop_sequences(self) -> list[int]:
        return [self._ids[_CLOSE], self._ids[_EOS]]

    def _text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _with_system(self, messages: list[Message]) -> list[Message]:
        messages = _order_tool_results(messages)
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
            [_tool_definition(tool) for tool in tools],
            ensure_ascii=False,
            separators=(",", ":"),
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
                arguments = json.loads(call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Ergo assistant tool call arguments must be a JSON object"
                    )
                payload = {"name": call.function.name, "arguments": arguments}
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
        ends = (self._ids[_CLOSE], self._ids[_EOS])
        end = next((i for i, token in enumerate(response) if token in ends), None)
        termination = ParseTermination.MALFORMED
        if end is not None:
            response = response[:end]
            termination = ParseTermination.STOP_SEQUENCE
        reasoning_close = self._ids[_REASONING_CLOSE]
        if reasoning_close in response:
            split = response.index(reasoning_close)
            reasoning, body = response[:split], response[split + 1 :]
        else:
            # The turn ended inside its reasoning block.
            reasoning, body = response, []
        calls, unparsed, text = [], [], []
        while self._ids[_CALL_OPEN] in body:
            start = body.index(self._ids[_CALL_OPEN])
            text += body[:start]
            body = body[start + 1 :]
            if self._ids[_CALL_CLOSE] not in body:
                raw, body = self.tokenizer.decode(body), []
                unparsed.append(
                    UnparsedToolCall(raw_text=raw, error="Ergo tool call is not closed")
                )
                break
            end = body.index(self._ids[_CALL_CLOSE])
            raw, body = self.tokenizer.decode(body[:end]), body[end + 1 :]
            try:
                calls.append(_tool_call(raw))
            except ValueError as error:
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
