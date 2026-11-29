
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .queries import (
    get_overview,
    get_procedure,
    list_procedures,
)


def create_app(
    database_path: str | Path | None = None,
) -> FastAPI:
    db_path = Path(
        database_path or os.getenv("TRODN_DB_PATH", "trodn.db")
    ).expanduser()

    app = FastAPI(
        title="Trodn Console",
        description="Local viewer for Trodn procedures.",
        version="0.2.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        ],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/overview")
    def overview():
        return get_overview(db_path)

    @app.get("/api/procedures")
    def procedures(
        query: str | None = Query(default=None, max_length=200),
        q: str | None = Query(default=None, max_length=200),
        status: str | None = None,
        origin: str | None = None,
    ):
        return list_procedures(
            db_path,
            query=query if query is not None else q,
            status=status,
            origin=origin,
        )

    @app.get("/api/procedures/{procedure_id}")
    def procedure_detail(procedure_id: str):
        result = get_procedure(db_path, procedure_id)

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Procedure not found",
            )

        return result

    return app


app = create_app()
