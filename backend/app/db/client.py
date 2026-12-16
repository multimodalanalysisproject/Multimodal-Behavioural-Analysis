"""MongoDB connection lifecycle using PyMongo's native async client."""

import logging

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings

logger = logging.getLogger("mba.db")


class Database:
    """Holds the single client for the app's lifetime (created in the FastAPI lifespan)."""

    def __init__(self, settings: Settings):
        self._client: AsyncMongoClient = AsyncMongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
            uuidRepresentation="standard",
            tz_aware=True,
        )
        self.db: AsyncDatabase = self._client[settings.mongodb_db]

    async def ping(self) -> bool:
        try:
            await self._client.admin.command("ping")
            return True
        except Exception as exc:  # any connection failure means "unavailable"
            logger.warning("MongoDB ping failed: %s", type(exc).__name__)
            return False

    async def close(self) -> None:
        await self._client.close()
