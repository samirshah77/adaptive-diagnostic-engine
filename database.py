"""
Async MongoDB client with Motor.
Creates all necessary indexes on startup for query performance.
"""
from loguru import logger
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, IndexModel

from app.core.config import settings

_client: AsyncIOMotorClient | None = None


async def connect_db() -> None:
    global _client
    _client = AsyncIOMotorClient(
        settings.MONGODB_URL,
        serverSelectionTimeoutMS=5_000,
        maxPoolSize=20,
    )
    # Verify connection
    await _client.admin.command("ping")
    logger.info("MongoDB connected | url={url} db={db}", url=settings.MONGODB_URL, db=settings.MONGODB_DB_NAME)
    await _create_indexes()


async def disconnect_db() -> None:
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB connection closed")


def get_db() -> AsyncIOMotorDatabase:
    if _client is None:
        raise RuntimeError("Database not initialised — call connect_db() first.")
    return _client[settings.MONGODB_DB_NAME]


async def _create_indexes() -> None:
    """
    Create MongoDB indexes for optimal query performance.
    Called once on startup; idempotent.
    """
    db = get_db()

    # questions — compound index for adaptive item selection query
    await db.questions.create_indexes([
        IndexModel([("difficulty", ASCENDING), ("topic", ASCENDING)], name="difficulty_topic"),
        IndexModel([("topic", ASCENDING)], name="topic"),
        IndexModel([("irt_b", ASCENDING)], name="irt_b"),
        IndexModel([("exposure_count", ASCENDING)], name="exposure_count"),
    ])

    # user_sessions — index for fast session lookup
    await db.user_sessions.create_indexes([
        IndexModel([("student_name", ASCENDING)], name="student_name"),
        IndexModel([("is_complete", ASCENDING)], name="is_complete"),
        IndexModel([("started_at", DESCENDING)], name="started_at_desc"),
    ])

    logger.debug("MongoDB indexes ensured")
