from collections.abc import Protocol

from slm_platform.models import GenerationRequest, GenerationResult


class ModelProvider(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate text for a validated request."""


class BaselineProvider:
    """Deterministic adapter used until a trained checkpoint is configured."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def generate(self, request: GenerationRequest) -> GenerationResult:
        suffix = " [baseline generation]"
        text = f"{request.prompt}{suffix}"
        return GenerationResult(
            text=text,
            model=self.model_name,
            input_tokens=len(request.prompt.split()),
            output_tokens=len(suffix.split()),
        )
