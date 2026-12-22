import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        admin_username="admin",
        admin_password=SecretStr("local-test-password"),
        jwt_secret_key=SecretStr("test-jwt-secret-key-that-is-at-least-32-bytes"),
        cors_origins=["https://ashfordr.github.io", "http://localhost:5173"],
        knowledge_dir=str(tmp_path / "knowledge"),
        data_dir=str(tmp_path / "data"),
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))
