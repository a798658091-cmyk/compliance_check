"""FastAPI 入口：检查点任务、报告、人工复核和测试前端。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, Field

from ..config.settings import API_HOST, API_PORT, EMBEDDING_DEVICE
from ..graph_pipeline import get_checkpointed_pipeline
from ..reporting import (
    FRONTEND_DIR,
    TEST_DOCS_DIR,
    list_contracts,
    list_reports,
    load_manual_reviews,
    load_report,
    merge_human_reviews,
    report_to_html,
    report_to_markdown,
    safe_named_file,
    save_manual_review,
)


try:
    from fastapi import FastAPI, HTTPException, Query, status
    from fastapi.responses import FileResponse, Response
    from fastapi.staticfiles import StaticFiles
except ModuleNotFoundError as exc:  # 允许未安装依赖时运行其余项目测试
    FastAPI = None  # type: ignore[assignment]
    FASTAPI_IMPORT_ERROR: ModuleNotFoundError | None = exc
else:
    FASTAPI_IMPORT_ERROR = None


class StartJobRequest(BaseModel):
    contract: str
    use_mineru: bool = True
    enable_web_search: bool = True
    device: str = Field(default=EMBEDDING_DEVICE, pattern="^(cuda|cpu)$")


class ManualReviewRequest(BaseModel):
    report: str
    result_id: str
    state: str = "PENDING"
    final_status: str | None = None
    notes: str = ""
    suggestion: str = ""


def _http_error(exc: Exception) -> "HTTPException":
    if FASTAPI_IMPORT_ERROR is not None:
        raise RuntimeError("FastAPI 尚未安装") from FASTAPI_IMPORT_ERROR
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail="文件不存在")
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail="任务不存在")
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


def create_app():
    if FastAPI is None:
        raise RuntimeError(
            "FastAPI 尚未安装。请运行："
            "D:\\python\\python.exe -m pip install -r requirements-api.txt"
        ) from FASTAPI_IMPORT_ERROR

    application = FastAPI(
        title="合同合规审查 API",
        version="1.0.0",
        description=(
            "基于 LangGraph SQLite 检查点的合同审查任务、恢复、"
            "报告读取和人工确认接口。"
        ),
    )
    pipeline = get_checkpointed_pipeline()

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "checkpoint": str(pipeline.checkpoint_db),
            "active_job_id": pipeline.active_job_id,
        }

    @application.get("/api/contracts")
    def contracts() -> dict[str, Any]:
        return {"contracts": list_contracts()}

    @application.get("/api/reports")
    def reports() -> dict[str, Any]:
        return {"reports": list_reports()}

    @application.get("/api/report")
    def report(name: str = Query(...)) -> dict[str, Any]:
        try:
            return load_report(name)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/reports/{report_name}")
    def report_rest(report_name: str) -> dict[str, Any]:
        try:
            return load_report(report_name)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post(
        "/api/jobs",
        status_code=status.HTTP_202_ACCEPTED,
    )
    def start_job(payload: StartJobRequest) -> dict[str, Any]:
        try:
            contract_path = safe_named_file(
                TEST_DOCS_DIR,
                payload.contract,
                {".pdf", ".txt"},
            )
            return pipeline.start(
                contract_path,
                use_mineru=payload.use_mineru,
                enable_web_search=payload.enable_web_search,
                device=payload.device,
            )
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/jobs")
    def job(id: str = Query(...)) -> dict[str, Any]:
        try:
            return pipeline.snapshot(id)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/checkpoint-jobs")
    def jobs() -> dict[str, Any]:
        return {"jobs": pipeline.list_jobs()}

    @application.get("/api/jobs/{job_id}")
    def job_rest(job_id: str) -> dict[str, Any]:
        try:
            return pipeline.snapshot(job_id)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post(
        "/api/jobs/{job_id}/resume",
        status_code=status.HTTP_202_ACCEPTED,
    )
    def resume_job(job_id: str) -> dict[str, Any]:
        try:
            return pipeline.resume(job_id)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/manual-review")
    def manual_review(report: str = Query(...)) -> dict[str, Any]:
        try:
            return load_manual_reviews(report)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.post("/api/manual-review")
    def update_manual_review(
        payload: ManualReviewRequest,
    ) -> dict[str, Any]:
        try:
            return save_manual_review(payload.model_dump())
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/document")
    def document(name: str = Query(...)):
        try:
            path = safe_named_file(
                TEST_DOCS_DIR,
                name,
                {".pdf", ".txt"},
            )
            media_type = (
                "application/pdf"
                if path.suffix.lower() == ".pdf"
                else "text/plain; charset=utf-8"
            )
            return FileResponse(path, media_type=media_type)
        except Exception as exc:
            raise _http_error(exc) from exc

    @application.get("/api/export")
    def export_report(
        report: str = Query(...),
        format: str = Query(default="json"),
    ):
        try:
            source = load_report(report)
            reviews = load_manual_reviews(report, source)
            merged = merge_human_reviews(source, reviews)
            stem = Path(report).stem.replace("_合规审查结果", "")
            export_format = format.lower()
            if export_format == "json":
                body = json.dumps(
                    merged,
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8")
                media_type = "application/json; charset=utf-8"
                filename = f"{stem}_人工复核版.json"
            elif export_format in {"md", "markdown"}:
                body = report_to_markdown(merged).encode("utf-8")
                media_type = "text/markdown; charset=utf-8"
                filename = f"{stem}_合规审查报告.md"
            elif export_format == "html":
                body = report_to_html(merged).encode("utf-8")
                return Response(
                    content=body,
                    media_type="text/html; charset=utf-8",
                )
            else:
                raise ValueError("仅支持 json、md、html 三种导出格式")
            return Response(
                content=body,
                media_type=media_type,
                headers={
                    "Content-Disposition": (
                        f"attachment; filename*=UTF-8''{quote(filename)}"
                    )
                },
            )
        except Exception as exc:
            raise _http_error(exc) from exc

    # API 路由先注册，最后把根路径交给现有原生前端。
    if FRONTEND_DIR.joinpath("index.html").is_file():
        application.mount(
            "/",
            StaticFiles(directory=str(FRONTEND_DIR), html=True),
            name="frontend",
        )
    return application


app = create_app() if FastAPI is not None else None


def main() -> int:
    if app is None:
        raise RuntimeError(
            "FastAPI 尚未安装。请运行："
            "D:\\python\\python.exe -m pip install -r requirements-api.txt"
        ) from FASTAPI_IMPORT_ERROR
    import uvicorn

    uvicorn.run(
        "backend.api.router:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
