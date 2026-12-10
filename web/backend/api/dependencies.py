"""Shared objects for the routes, loaded once at startup (see main.py lifespan)."""
from fastapi import HTTPException, Request


def get_state(request: Request):
    return request.app.state


def get_engine(request: Request):
    return request.app.state.engine


def get_plots(request: Request):
    return request.app.state.plots


def require_image_index(request: Request):
    if not request.app.state.image_index.exists():
        raise HTTPException(400, 'Photo search is not available yet: the image index has not been built.')
