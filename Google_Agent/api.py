"""Project FastAPI entrypoint for `uvicorn api:app --reload`."""

from src.interfaces.api import app

__all__ = ["app"]
