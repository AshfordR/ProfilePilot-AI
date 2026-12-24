def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_knowledge_status_reports_not_ready(client):
    response = client.get("/api/knowledge/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "not_ready",
        "documents": 0,
        "chunks": 0,
        "sources": {},
    }


def test_chat_validates_question_and_reports_not_ready(client):
    invalid = client.post("/api/chat", json={"question": ""})
    unavailable = client.post("/api/chat", json={"question": "What projects has Ashford built?"})

    assert invalid.status_code == 422
    assert unavailable.status_code == 503


def test_token_issued_for_valid_admin_credentials(client):
    response = client.post(
        "/api/auth/token",
        json={"username": "admin", "password": "local-test-password"},
    )

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["expires_in"] == 1800
    assert response.json()["access_token"]


def test_invalid_admin_credentials_are_rejected(client):
    response = client.post(
        "/api/auth/token",
        json={"username": "admin", "password": "wrong-password"},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_ingestion_requires_valid_bearer_token(client):
    unauthorized = client.post("/api/ingest")
    token_response = client.post(
        "/api/auth/token",
        json={"username": "admin", "password": "local-test-password"},
    )
    token = token_response.json()["access_token"]
    authorized_missing_file = client.post(
        "/api/ingest",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert unauthorized.status_code == 401
    assert authorized_missing_file.status_code == 422


def test_cors_allows_configured_origin_only(client):
    allowed = client.options(
        "/api/chat",
        headers={
            "Origin": "https://ashfordr.github.io",
            "Access-Control-Request-Method": "POST",
        },
    )
    rejected = client.options(
        "/api/chat",
        headers={
            "Origin": "https://not-approved.example",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert allowed.headers["access-control-allow-origin"] == "https://ashfordr.github.io"
    assert "access-control-allow-origin" not in rejected.headers


def test_markdown_ingestion_rejects_by_extension_without_jwt(client):
    response = client.post(
        "/api/ingest",
        files={"file": ("notes.txt", b"not supported", "text/plain")},
    )

    assert response.status_code == 401
