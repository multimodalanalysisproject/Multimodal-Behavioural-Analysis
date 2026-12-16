"""Health endpoint: reports whether the API and its database are reachable.

Returns HTTP 200 when everything is reachable and 503 when the database is not,
so it can serve as a readiness check.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

import mba_ml
from app import __version__
from app.api.deps import get_database
from app.core.config import Settings, get_settings
from app.db.client import Database
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    response: Response,
    database: Annotated[Database, Depends(get_database)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    db_ok = await database.ping()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_version=__version__,
        environment=settings.app_env,
        database="ok" if db_ok else "unavailable",
        ml_package_version=mba_ml.__version__,
    )
