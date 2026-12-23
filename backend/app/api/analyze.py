from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.api.errors import internal_error
from app.api.scan_runtime import run_scan
from app.language_registry import detect_language
from app.schemas.request import AnalyzeRequest
from app.schemas.response import AnalyzeResponse
from app.services.analyzer import analyze_code
from app.services.ml_service import score_code
from app.services.result_service import build_response, persist

router = APIRouter(tags=["Analysis"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
)
async def analyze(request: AnalyzeRequest):
    """
    Analyze source code for vulnerabilities.

    The result is stored, and can be fetched again with
    `GET /analysis/{analysis_id}`.
    """

    response = await run_scan(_analyze, request)
    return await run_in_threadpool(persist, response, kind="snippet", code=request.code)


def _analyze(request):
    try:
        language = request.language
        if language == "auto":
            language = detect_language(request.code, filename=request.filename)
        result = analyze_code(code=request.code, language=language)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise internal_error(error, "Analysis") from error

    return build_response(
        result,
        request.filename,
        ml_prediction=score_code(request.code, result["language"]),
    )
