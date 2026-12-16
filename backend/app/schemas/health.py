from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_version: str
    environment: str
    database: Literal["ok", "unavailable"]
    ml_package_version: str
