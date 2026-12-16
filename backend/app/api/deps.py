"""Shared FastAPI dependencies."""

from fastapi import Request

from app.db.client import Database


def get_database(request: Request) -> Database:
    return request.app.state.database
