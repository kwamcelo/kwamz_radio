"""The web page friends use to upload exports (ZIPs are painful on an iPhone)."""

import json
from functools import cache
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from kwamz_api.settings import Settings

router = APIRouter(include_in_schema=False)

PAGE = Path(__file__).resolve().parents[1] / "static" / "upload.html"


@cache
def _template() -> str:
    return PAGE.read_text()


def render_upload_page(settings: Settings) -> str:
    config = {
        "supabaseUrl": settings.supabase_url,
        "supabaseKey": settings.supabase_publishable_key,
    }
    # Safe inside <script>: no "</script>" or HTML comment can be formed.
    js = json.dumps(config).replace("<", "\\u003c")
    return _template().replace("__CONFIG__", js)


@router.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request) -> HTMLResponse:
    return HTMLResponse(
        request.app.state.upload_page,
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        },
    )
