from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    environment: str = "development"
    model_name: str = "baseline"
    max_input_tokens: int = 512
    max_output_tokens: int = 256

    model_config = SettingsConfigDict(env_prefix="SLM_", env_file=".env", extra="ignore")


settings = Settings()
