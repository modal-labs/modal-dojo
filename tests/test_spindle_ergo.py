"""Amazon Ergo on Spindle: chat format, preset, and async reporting."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("tinker_cookbook")

CONTROLS = ("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>")


class _Characters:
    """One token per character, with the control tokens above them."""

    name_or_path = "characters"
    ids = {name: 0x110000 + index for index, name in enumerate(CONTROLS)}

    def convert_tokens_to_ids(self, token):
        return self.ids[token]

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def decode(self, tokens):
        names = {token: name for name, token in self.ids.items()}
        return "".join(names.get(token) or chr(token) for token in tokens)


def test_ergo_prompt_frames_turns_with_control_tokens():
    from modal_dojo.frameworks.spindle.ergo import DEFAULT_SYSTEM_PROMPT, ErgoRenderer

    tokenizer = _Characters()
    renderer = ErgoRenderer(tokenizer)
    prompt = renderer.build_generation_prompt(
        [
            {"role": "user", "content": "Hi <ctrl100>"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "A greeting."},
                    {"type": "text", "text": "Hello!"},
                ],
            },
            {"role": "tool", "content": "ok"},
        ]
    ).to_ints()
    assert tokenizer.decode(prompt) == (
        f"System<ctrl0>{DEFAULT_SYSTEM_PROMPT}<ctrl100>"
        "\nUser<ctrl0>Hi <ctrl100><ctrl100>"
        "\nAssistant<ctrl0><ctrl1>A greeting.<ctrl2>Hello!<ctrl100>"
        "\nCodeExecutor<ctrl0>ok<ctrl100>"
        "\nAssistant<ctrl0><ctrl1>"
    )
    # The control token a user spelled out stays text.
    assert prompt.count(tokenizer.ids["<ctrl100>"]) == 4
    assert renderer.get_stop_sequences() == [tokenizer.ids["<ctrl100>"]]


def test_ergo_response_parses_reasoning_text_and_tool_calls():
    from tinker_cookbook.renderers.base import ParseTermination

    from modal_dojo.frameworks.spindle.ergo import ErgoRenderer

    tokenizer = _Characters()
    renderer = ErgoRenderer(tokenizer)
    ids = tokenizer.ids
    response = (
        tokenizer.encode("Use bash.")
        + [ids["<ctrl2>"]]
        + tokenizer.encode("Listing.")
        + [ids["<ctrl3>"]]
        + tokenizer.encode('{"name":"bash","arguments":{"command":"ls"}}')
        + [ids["<ctrl4>"], ids["<ctrl100>"]]
    )
    message, termination = renderer.parse_response(response)
    assert termination is ParseTermination.STOP_SEQUENCE
    assert message["content"] == [
        {"type": "thinking", "thinking": "Use bash."},
        {"type": "text", "text": "Listing."},
    ]
    (call,) = message["tool_calls"]
    assert (call.function.name, call.function.arguments) == (
        "bash",
        '{"command": "ls"}',
    )
    # The parsed turn renders back to the tokens it came from.
    context = SimpleNamespace(idx=1)
    assert list(renderer.render_message(message, context).output[0].tokens) == response

    _, termination = renderer.parse_response(tokenizer.encode("still reasoning"))
    assert termination is ParseTermination.MALFORMED


def test_ergo_lora_256k_samples_while_it_trains(monkeypatch):
    from modal_dojo.common.dataset import HuggingFaceDataset
    from modal_dojo.train_recipes.spindle_recipe import ergo_lora_256k

    monkeypatch.delenv("TINKER_BASE_URL", raising=False)
    dataset = HuggingFaceDataset(
        "zhuzilin/dapo-math-17k",
        input_column="prompt",
        output_column="label",
        input_format="messages",
    )
    recipe = ergo_lora_256k(
        dataset,
        lambda response, label: 0.0,
        batch_size=4,
        learning_rate=5e-5,
        base_url="https://example.modal.run",
    )
    config = recipe.program.config
    assert (config.model_name, config.renderer_name) == ("Amazon-FMR/Ergo-bf16", "ergo")
    assert (config.lora_rank, config.max_tokens, config.learning_rate) == (
        32,
        245760,
        5e-5,
    )
    assert (config.dataset_builder.batch_size, config.dataset_builder.group_size) == (
        4,
        8,
    )
    assert config.async_config.groups_per_batch == 4
    assert config.async_config.max_steps_off_policy == 3
    assert config.base_url == recipe.base_url == "https://example.modal.run"
    assert recipe.requirements.context_length == 262144


def test_async_steps_report_the_groups_they_train_on(monkeypatch):
    from tinker_cookbook.rl import rollouts
    from tinker_cookbook.rl import train as rl_train

    from modal_dojo.frameworks.spindle import cookbook

    async def train_groups(config, env_group_builders_P, trajectory_groups_P):
        return "sampling client", {}

    # install() patches these modules in place.
    for module, name in (
        (rl_train.ml_log, "setup_logging"),
        (rl_train.trace, "trace_iteration"),
        (rollouts, "do_group_rollout"),
        *((rl_train, name) for name in cookbook._PHASE_FUNCTIONS.values()),
    ):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(rl_train, "do_train_step_and_get_sampling_client", train_groups)
    reported = []
    monkeypatch.setattr(
        cookbook,
        "report_rollouts",
        lambda run, step, samples, metrics: reported.append((step, samples)),
    )
    monkeypatch.setattr(cookbook, "report_status", lambda *args, **kwargs: None)

    run = SimpleNamespace(framework_status=None, metrics={})
    context = SimpleNamespace(run=run, log_metrics=lambda step, **metrics: None)
    reporter = cookbook._Reporter(context, _Characters(), asynchronous=True)
    reporter.install(rl_train)

    transition = SimpleNamespace(
        ob=SimpleNamespace(to_ints=lambda: [ord("q")]),
        ac=SimpleNamespace(tokens=[ord("a")]),
        reward=0.0,
    )
    group = SimpleNamespace(
        trajectories_G=[SimpleNamespace(transitions=[transition])],
        final_rewards_G=[1.0],
        metrics_G=None,
    )
    builder = SimpleNamespace(logging_tags=lambda: ["math"])
    asyncio.run(
        rl_train.do_train_step_and_get_sampling_client(None, [builder], [group])
    )
    reporter.log_metrics({"training_client/step": 3, "progress/done_frac": 0.5})

    ((step, (sample,)),) = reported
    assert (step, sample.prompt, sample.response, sample.score) == (3, "q", "a", 1.0)
