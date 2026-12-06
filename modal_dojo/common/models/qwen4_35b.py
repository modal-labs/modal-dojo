"""Qwen4-35B-A3B model configuration for Miles."""

from .base import HFModelConfiguration, parse_qwen3_6_response


class Qwen4_35B(HFModelConfiguration):
    """Qwen4-35B-A3B BF16 checkpoint with architecture supplied by Miles."""

    model_name = "Qwen/Qwen4-35B-A3B"
    revision = "849378c8db0d4537b7c6731738147378729d8920"
    response_parser = staticmethod(parse_qwen3_6_response)
