"""Vercel serverless entrypoint for the Smart Waste Segregation FastAPI app."""

from backend.app import app

__all__ = ["app"]
