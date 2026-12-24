"""First-party REST API for cached BridgeWebs postmortems."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Optional

import duckdb

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

import bridgewebs_postmortem_service as service


app = FastAPI(title="BridgeWebs Postmortem API", version="1.0.0")


class SqlRequest(BaseModel):
    player_name: str
    sql: str
    club: Optional[str] = None
    session_id: Optional[str] = None
    limit: int = 500


class SqlBatchRequest(BaseModel):
    player_name: str
    statements: List[str]
    club: Optional[str] = None
    session_id: Optional[str] = None
    limit: int = 500


def _run(callable_, /, *args, **kwargs):
    try:
        return callable_(*args, **kwargs)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except duckdb.Error as exc:     # audit 2026-12-03 P7: was a bare HTTP 500
        raise HTTPException(status_code=422, detail=f"SQL error: {exc}") from exc


@app.get("/health")
def health() -> dict:
    info = _run(service.dataset_info)
    return {"status": "ok", "service": "bridgewebs-postmortem-api", **info}


@app.get("/bridgewebs/dataset-info")
def dataset_info() -> dict:
    return _run(service.dataset_info)


@app.get("/bridgewebs/sessions")
def sessions(
    club: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    rows = _run(service.list_cached_postmortems, club)[:limit]
    return {"sessions": rows, "count": len(rows)}


@app.get("/bridgewebs/players")
def players(
    club: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
) -> dict:
    frame, meta = _run(service.load_postmortem, None, club, session_id)
    names = _run(service.player_names, frame)
    return {"meta": meta, "players": names, "count": len(names)}


@app.get("/bridgewebs/boards")
def boards(
    player_name: str,
    club: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
    only_my_boards: bool = Query(True),
    columns: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=5000),
) -> dict:
    frame, meta = _run(service.load_postmortem, player_name, club, session_id)
    selected = [column.strip() for column in columns.split(",")] if columns else None
    return _run(
        service.board_results,
        frame,
        meta,
        only_my_boards=only_my_boards,
        columns=selected,
        limit=limit,
    )


@app.post("/bridgewebs/sql")
def sql(request: SqlRequest) -> dict:
    frame, meta = _run(
        service.load_postmortem,
        request.player_name,
        request.club,
        request.session_id,
    )
    result = _run(service.run_sql, frame, request.sql, meta, limit=request.limit)
    result["meta"] = meta
    return result


@app.post("/bridgewebs/sql-batch")
def sql_batch(request: SqlBatchRequest) -> dict:
    """Several statements on one loaded session: results[i] answers statements[i]; a failing
    statement carries "error" in its slot and the rest still run. Used by the MCP report jobs."""
    if not request.statements:
        raise HTTPException(status_code=422, detail="statements is empty")
    if len(request.statements) > service.MAX_BATCH_STATEMENTS:
        raise HTTPException(status_code=422, detail=f"at most {service.MAX_BATCH_STATEMENTS} statements in one batch")
    frame, meta = _run(service.load_postmortem, request.player_name, request.club, request.session_id)
    results = _run(service.run_sql_batch, frame, request.statements, meta, limit=request.limit)
    return {"results": results, "meta": meta}


@app.get("/bridgewebs/schema")
def schema(
    club: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
    pattern: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=5000),
) -> dict:
    frame, _meta = _run(service.load_postmortem, None, club, session_id)
    return _run(service.schema_columns, frame, pattern=pattern, limit=limit)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("BRIDGEWEBS_POSTMORTEM_API_PORT", "8521"))
    print(
        f"[bridgewebs-postmortem-api] start "
        f"{datetime.now(timezone.utc).isoformat()} port={port}",
        flush=True,
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
