"""
SilhouetteFit - FastAPI Main Application Entry Point
Parametric Virtual Fitting Room & Garment Visualization Platform
"""

import sys
import os

# Add backend directory to sys.path for proper app module resolution
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from app.api.routes import router

app = FastAPI(
    title="SilhouetteFit API",
    description=(
        "SilhouetteFit: Centimeter-based parametric 2D body silhouette generation and "
        "Thin-Plate Spline (TPS) garment visualization engine."
    ),
    version="1.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS (Cross-Origin Resource Sharing) configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local development and Vite frontend
    allow_methods=["*"],
    allow_headers=["*"],
)
# Base64 image payloads shrink by roughly the 33% base64 overhead
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

# Include API routes
app.include_router(router)


@app.get("/")
def root():
    return {
        "project": "SilhouetteFit",
        "status": "Active",
        "documentation": "/docs",
        "message": "SilhouetteFit Parametric Virtual Fitting Engine Running Successfully."
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
