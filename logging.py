"""
Structured logging configuration using loguru.
Outputs JSON in production, coloured text in debug mode.
"""
import logging
import sys
from loguru import logger
from app.core.config import settings


class InterceptHandler(logging.Handler):
    """Redirect stdlib logging → loguru (captures uvicorn, motor, etc.)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def configure_logging() -> None:
    logger.remove()

    if settings.DEBUG:
        fmt = (
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        )
        logger.add(sys.stderr, format=fmt, level=settings.LOG_LEVEL, colorize=True)
    else:
        # JSON for log aggregators (Datadog, CloudWatch, etc.)
        logger.add(
            sys.stderr,
            format="{message}",
            level=settings.LOG_LEVEL,
            serialize=True,
        )

    # Intercept uvicorn / fastapi / motor logs
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi", "motor"):
        log = logging.getLogger(name)
        log.handlers = [InterceptHandler()]
        log.propagate = False
