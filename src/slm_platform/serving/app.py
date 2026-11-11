from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from slm_platform.config import settings
from slm_platform.models import GenerationRequest
from slm_platform.models.provider import BaselineProvider, ModelProvider

app = FastAPI(title="SLM Platform API", version="0.1.0")
provider: ModelProvider = BaselineProvider(settings.model_name)


class GeneratePayload(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)
    max_new_tokens: int = Field(default=64, ge=1, le=1024)
    temperature: float = Field(default=0.8, gt=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "environment": settings.environment}


@app.post("/v1/generate")
def generate(payload: GeneratePayload) -> dict[str, object]:
    if len(payload.prompt.split()) > settings.max_input_tokens:
        raise HTTPException(status_code=413, detail="prompt exceeds configured token limit")
    result = provider.generate(GenerationRequest(**payload.model_dump()))
    return {"text": result.text, "model": result.model, "usage": {"input_tokens": result.input_tokens, "output_tokens": result.output_tokens}}
