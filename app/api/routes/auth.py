from datetime import datetime, timedelta, timezone
import secrets

import jwt
from fastapi import APIRouter, HTTPException, Request, status

from app.core.config import Settings
from app.core.security import create_access_token
from app.schemas.auth import LoginRequest, TokenResponse

router = APIRouter(prefix="/api/auth", tags=["authentication"])


@router.post("/token", response_model=TokenResponse)
def issue_token(payload: LoginRequest, request: Request) -> TokenResponse:
    settings: Settings = request.app.state.settings
    if not settings.admin_username or not settings.admin_password:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin authentication is not configured",
        )

    username_matches = secrets.compare_digest(
        payload.username.encode("utf-8"),
        settings.admin_username.encode("utf-8"),
    )
    password_matches = secrets.compare_digest(
        payload.password.get_secret_value().encode("utf-8"),
        settings.admin_password.get_secret_value().encode("utf-8"),
    )
    if not (username_matches and password_matches):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=settings.access_token_expire_minutes)
    token = create_access_token(
        subject=settings.admin_username,
        issued_at=now,
        expires_at=expires_at,
        secret=settings.jwt_secret_key.get_secret_value(),
        issuer=settings.jwt_issuer,
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
    )
