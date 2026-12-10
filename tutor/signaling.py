import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

from aiohttp import web
from aiortc import RTCSessionDescription
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tutor.motion.theme import THEME_PATH
from tutor.transport import Connection, negotiate

CLIENT_ROOT = Path(__file__).resolve().parent.parent / "client"
HOST = "127.0.0.1"
CONNECTIONS = web.AppKey("connections", set[Connection])
MOTION_MODULES: tuple[str, ...] = (
    "evaluate.mjs",
    "state.mjs",
    "runtime.mjs",
    "clock.mjs",
    "ease.mjs",
    "compile.mjs",
    "report.mjs",
    "primitives.mjs",
    "surface.mjs",
    "painter.mjs",
    "libs.mjs",
    "mathml.mjs",
    "typeset.mjs",
    "glyphs.mjs",
    "terms.mjs",
    "stage.mjs",
    "layout.mjs",
    "labels.mjs",
    "camera.mjs",
    "blocks.mjs",
    "descent.mjs",
    "structures.mjs",
    "systems.mjs",
    "motions.mjs",
    "check.mjs",
    "host.mjs",
    "frame.mjs",
    "page.mjs",
    "custom.mjs",
    "table.mjs",
    "piece.mjs",
    "look.mjs",
    "text.mjs",
    "data.mjs",
    "shapes.mjs",
    "particles.mjs",
    "board.mjs",
)
CORS = {"Access-Control-Allow-Origin": "*"}
NO_CACHE = {"Cache-Control": "no-cache"}

logger = logging.getLogger(__name__)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=200)
    folder: Path | None = None
    starting_from: str = Field(default="", max_length=1000)

    @field_validator("subject", "starting_from", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("folder", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if value in ("", None) else value

    @field_validator("folder", mode="after")
    @classmethod
    def _readable_directory(cls, path: Path | None) -> Path | None:
        if path is None:
            return None
        try:
            resolved = path.expanduser().resolve()
            readable = resolved.is_dir() and os.access(resolved, os.R_OK)
        except (OSError, RuntimeError):
            readable = False
        if not readable:
            raise ValueError("folder is not a readable directory")
        return resolved


async def _close_connections(app: web.Application) -> None:
    await asyncio.gather(
        *(connection.close() for connection in app[CONNECTIONS]), return_exceptions=True
    )
    app[CONNECTIONS].clear()


def _allowed_origins(request: web.Request) -> set[str]:
    port = request.transport.get_extra_info("sockname")[1]
    return {f"http://{HOST}:{port}", f"http://localhost:{port}"}


def create_app(
    client_root: Path = CLIENT_ROOT,
    on_connection: Callable[[Connection, SessionRequest], None] | None = None,
    *,
    look: bool = False,
) -> web.Application:
    app = web.Application()
    app[CONNECTIONS] = set()
    theme_path = THEME_PATH

    async def index(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "index.html", headers=NO_CACHE)

    async def script(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "client.js", headers=NO_CACHE)

    async def frame(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            client_root / "frame.html",
            headers={**NO_CACHE, "Content-Security-Policy": "frame-ancestors 'self'"},
        )

    async def visuals(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "visuals.js", headers=NO_CACHE)

    async def cues(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "cues.js", headers=NO_CACHE)

    async def panel(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            client_root / "panel.mjs", headers={**NO_CACHE, "Content-Type": "text/javascript"}
        )

    async def latest(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            client_root / "latest.mjs", headers={**NO_CACHE, "Content-Type": "text/javascript"}
        )

    async def compose(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            client_root / "compose.mjs", headers={**NO_CACHE, "Content-Type": "text/javascript"}
        )

    async def visual_check(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "visual_check.html", headers=NO_CACHE)

    async def bench_mermaid(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "bench_mermaid.html", headers=NO_CACHE)

    async def look_page(request: web.Request) -> web.FileResponse:
        return web.FileResponse(client_root / "look.html", headers=NO_CACHE)

    async def vendor(request: web.Request) -> web.FileResponse:
        root = (client_root / "vendor").resolve()
        target = (root / request.match_info["path"]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise web.HTTPNotFound()
        if target.suffix in (".js", ".mjs"):
            return web.FileResponse(target, headers={**CORS, "Content-Type": "text/javascript"})
        return web.FileResponse(target, headers=CORS)

    def motion_module(path: Path) -> Callable[[web.Request], Awaitable[web.FileResponse]]:
        async def handler(request: web.Request) -> web.FileResponse:
            return web.FileResponse(
                path, headers={**CORS, **NO_CACHE, "Content-Type": "text/javascript"}
            )

        return handler

    async def motion_theme(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            theme_path, headers={**CORS, **NO_CACHE, "Content-Type": "application/json"}
        )

    async def offer(request: web.Request) -> web.Response:
        origin = request.headers.get("Origin")
        if origin is not None and origin not in _allowed_origins(request):
            logger.warning("offer_rejected reason=origin")
            return web.json_response({"error": "cross origin offer"}, status=403)
        try:
            payload = json.loads(await request.text())
        except json.JSONDecodeError:
            logger.warning("offer_rejected reason=not_json")
            return web.json_response({"error": "expected a json offer"}, status=400)
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("sdp"), str)
            or payload.get("type") != "offer"
        ):
            logger.warning("offer_rejected reason=malformed")
            return web.json_response({"error": "expected a json offer"}, status=400)
        try:
            session = SessionRequest.model_validate(payload.get("session"))
        except ValidationError:
            logger.warning("offer_rejected reason=session")
            return web.json_response({"error": "expected a session"}, status=400)

        try:
            connection, answer = await negotiate(
                RTCSessionDescription(sdp=payload["sdp"], type="offer")
            )
        except (AssertionError, ValueError):
            # aiortc's sdp parser asserts on a truncated m-line instead of raising ValueError
            logger.warning("offer_rejected reason=bad_sdp")
            return web.json_response({"error": "expected a json offer"}, status=400)
        request.app[CONNECTIONS].add(connection)

        def forget() -> None:
            request.app[CONNECTIONS].discard(connection)

        connection.on_close(forget)
        if on_connection is not None:
            on_connection(connection, session)
        logger.info("offer_answered live=%d", len(request.app[CONNECTIONS]))
        return web.json_response({"sdp": answer.sdp, "type": answer.type})

    if look:
        app.router.add_get("/look.html", look_page)
    else:
        app.router.add_get("/", index)
        app.router.add_get("/client.js", script)
        app.router.add_get("/frame.html", frame)
        app.router.add_get("/visuals.js", visuals)
        app.router.add_get("/cues.js", cues)
        app.router.add_get("/panel.mjs", panel)
        app.router.add_get("/latest.mjs", latest)
        app.router.add_get("/compose.mjs", compose)
        app.router.add_get("/visual_check.html", visual_check)
        app.router.add_get("/bench_mermaid.html", bench_mermaid)
        app.router.add_post("/offer", offer)
    app.router.add_get("/vendor/{path:.+}", vendor)
    for name in MOTION_MODULES:
        app.router.add_get(f"/motion/{name}", motion_module(client_root / "motion" / name))
    app.router.add_get("/motion/theme.json", motion_theme)
    app.on_shutdown.append(_close_connections)
    return app
