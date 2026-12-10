from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: str = "change-me-local-dev-key"
    webhook_secret: str = "change-me-webhook-secret"
    database_url: str = "sqlite+aiosqlite:///./data/splat.db"
    redis_url: str = "redis://localhost:6380/0"

    storage_backend: str = "s3"  # "s3" | "local"
    local_storage_dir: str = "./data/storage"
    s3_endpoint: str = "http://localhost:9100"
    s3_public_endpoint: str = "http://localhost:9100"
    s3_bucket: str = "splat-assets"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_region: str = "us-east-1"

    viewer_base_url: str = "http://localhost:3100"
    cors_origins: str = "http://localhost:3100,http://localhost:5173"
    default_vram_profile: str = "standard_8gb"
    trainer_backend: str = "gsplat"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
