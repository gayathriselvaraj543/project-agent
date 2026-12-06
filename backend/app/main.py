from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.documents import router as documents_router
from app.api.routes.datasets import router as datasets_router
from app.api.routes.analysis import router as analysis_router
from app.api.routes.symbol_detection import router as symbol_detection_router
from app.api.routes.electrical_text import router as electrical_text_router
from app.api.routes.wire_geometry import router as wire_geometry_router
from app.api.routes.health import router as health_router

app = FastAPI(title="Electrical Wiring Diagram Extraction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api")
app.include_router(documents_router, prefix="/api")
app.include_router(datasets_router, prefix="/api")
app.include_router(analysis_router, prefix="/api")
app.include_router(symbol_detection_router, prefix="/api")
app.include_router(electrical_text_router, prefix="/api")
app.include_router(wire_geometry_router, prefix="/api")
