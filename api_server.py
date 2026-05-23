from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from arabic_v2v_openai import Config, Orchestrator, TurnMetrics


DEFAULT_FRONTEND_ORIGINS = (
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
)

STOP_TIMEOUT_SECONDS = 12.0
READY_TIMEOUT_SECONDS = 90.0
PROJECT_DIR = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = PROJECT_DIR / "react" / "dist"
FRONTEND_DIST_ROOT = FRONTEND_DIST_DIR.resolve()


class TextTurnRequest(BaseModel):
    text: str = Field(..., min_length=1)


class EventBus:
    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._clients_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.Queue[Dict[str, Any]]] = None
        self._dispatcher_task: Optional[asyncio.Task] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._queue = asyncio.Queue(maxsize=1000)
        self._dispatcher_task = loop.create_task(self._dispatch_loop())

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        with self._clients_lock:
            self._clients.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        with self._clients_lock:
            self._clients.discard(websocket)

    async def broadcast(self, event: Dict[str, Any]) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        if not clients:
            return

        stale: list[WebSocket] = []
        for websocket in clients:
            try:
                await websocket.send_json(event)
            except Exception:
                stale.append(websocket)

        if stale:
            with self._clients_lock:
                for websocket in stale:
                    self._clients.discard(websocket)

    def publish_threadsafe(self, event: Dict[str, Any]) -> None:
        loop = self._loop
        queue = self._queue
        if loop is None or queue is None or not loop.is_running():
            return

        def enqueue() -> None:
            try:
                queue.put_nowait(dict(event))
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                    queue.task_done()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(dict(event))

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(enqueue)

    async def close(self) -> None:
        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dispatcher_task
            self._dispatcher_task = None

        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for websocket in clients:
            with contextlib.suppress(Exception):
                await websocket.close()

    async def _dispatch_loop(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            try:
                await self.broadcast(event)
            finally:
                self._queue.task_done()


class SystemController:
    def __init__(self, event_bus: EventBus) -> None:
        self.event_bus = event_bus
        self.config = Config.from_env()
        self.orchestrator: Optional[Orchestrator] = None
        self.task: Optional[asyncio.Task] = None
        self.turn_tasks: Set[asyncio.Task] = set()
        self.lock = asyncio.Lock()
        self.turn_lock = asyncio.Lock()
        self.current_state = "stopped"
        self.current_error: Optional[str] = None

    async def start(self) -> Dict[str, Any]:
        async with self.lock:
            if self._is_running_locked():
                return await self.status()

            self.config = Config.from_env()
            self.current_state = "STARTING"
            self.current_error = None
            self.orchestrator = Orchestrator(
                self.config,
                event_bus=self.event_bus,
                turn_lock=self.turn_lock,
            )
            self.task = asyncio.create_task(self._run_orchestrator(self.orchestrator))
            self.event_bus.publish_threadsafe({"type": "state", "state": "STARTING"})
            self.event_bus.publish_threadsafe({"type": "face", "mode": "loading"})
            return await self.status()

    async def stop(self) -> Dict[str, Any]:
        turn_tasks: list[asyncio.Task] = []
        async with self.lock:
            turn_tasks = [turn_task for turn_task in self.turn_tasks if not turn_task.done()]
            for turn_task in turn_tasks:
                turn_task.cancel()

            orchestrator = self.orchestrator
            task = self.task
            if orchestrator is None or task is None or task.done():
                self.current_state = "stopped"
                return await self.status()

            orchestrator.stop_event.set()
            with contextlib.suppress(Exception):
                orchestrator.audio_player.stop_current()
                orchestrator.audio_player.clear_queue()
                orchestrator.audio_in.clear()

        try:
            await asyncio.wait_for(task, timeout=STOP_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        if turn_tasks:
            await asyncio.gather(*turn_tasks, return_exceptions=True)

        self.current_state = "stopped"
        self.event_bus.publish_threadsafe({"type": "state", "state": "stopped"})
        self.event_bus.publish_threadsafe({"type": "face", "mode": "idle"})
        return await self.status()

    async def restart(self) -> Dict[str, Any]:
        await self.stop()
        return await self.start()

    async def interrupt(self) -> Dict[str, Any]:
        async with self.lock:
            orchestrator = self.orchestrator
            if orchestrator is not None and self._is_running_locked():
                orchestrator.audio_player.stop_current()
                orchestrator.audio_player.clear_queue()
                orchestrator.audio_in.clear()
                orchestrator.dashboard.log("[INTERRUPT] playback and queued audio cleared", "yellow")
        return await self.status()

    async def status(self) -> Dict[str, Any]:
        running = self.task is not None and not self.task.done()
        metrics = self._metrics_snapshot()
        state = metrics.get("state") if running else self.current_state
        return {
            "running": running,
            "state": state,
            "network_mode": self.config.network_mode,
            "tts_enabled": self.config.tts_enabled,
            "rag_enabled": self._rag_enabled(),
            "last_user_text": metrics.get("last_user_text", ""),
            "last_assistant_text": metrics.get("last_assistant_text", ""),
        }

    async def metrics(self) -> Dict[str, Any]:
        return self._metrics_snapshot()

    async def submit_text_turn(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("Text turn cannot be empty.")

        await self._wait_until_ready()
        orchestrator = self.orchestrator
        if orchestrator is None or self.task is None or self.task.done():
            raise RuntimeError("Voice system is not running. Start it before submitting text turns.")

        async with self.turn_lock:
            orchestrator.audio_player.stop_current()
            orchestrator.audio_player.clear_queue()
            await orchestrator._handle_text_turn(text)
        return await self.status()

    async def submit_text_turn_background(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("Text turn cannot be empty.")

        if self.task is None or self.task.done():
            await self.start()

        task = asyncio.create_task(self._submit_text_turn_background_task(text))
        self.turn_tasks.add(task)
        task.add_done_callback(self.turn_tasks.discard)

        status = await self.status()
        self.event_bus.publish_threadsafe({"type": "transcript", "text": text})
        self.event_bus.publish_threadsafe({"type": "assistant_text", "text": ""})
        return {"accepted": True, **status, "last_user_text": text, "last_assistant_text": ""}

    def safe_config(self) -> Dict[str, Any]:
        data = asdict(self.config)
        data.pop("openai_api_key", None)
        data["openai_api_key_configured"] = bool(self.config.openai_api_key)
        return data

    async def _run_orchestrator(self, orchestrator: Orchestrator) -> None:
        errored = False
        try:
            await orchestrator.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            errored = True
            self.current_error = str(exc)
            self.current_state = "ERROR"
            self.event_bus.publish_threadsafe({"type": "error", "message": str(exc)})
            self.event_bus.publish_threadsafe({"type": "state", "state": "ERROR"})
            self.event_bus.publish_threadsafe({"type": "face", "mode": "error"})
        finally:
            if not errored:
                self.current_state = "stopped"

    async def _submit_text_turn_background_task(self, text: str) -> None:
        try:
            await self.submit_text_turn(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            message = str(exc)
            self.current_error = message
            self.event_bus.publish_threadsafe({"type": "error", "message": message})

    async def _wait_until_ready(self) -> None:
        started_at = asyncio.get_running_loop().time()
        while True:
            task = self.task
            if self.orchestrator is None or task is None:
                raise RuntimeError("Voice system is not running. Start it before submitting text turns.")
            if task.done():
                raise RuntimeError("Voice system is not running. Start it before submitting text turns.")

            state = self._metrics_snapshot().get("state", "")
            normalized = str(state).strip().strip("[]").lower()
            if not normalized.startswith("startup") and not normalized.startswith("starting"):
                return

            if asyncio.get_running_loop().time() - started_at > READY_TIMEOUT_SECONDS:
                raise TimeoutError("Voice system did not become ready in time.")
            await asyncio.sleep(0.1)

    def _metrics_snapshot(self) -> Dict[str, Any]:
        if self.orchestrator is not None:
            return self.orchestrator.dashboard.snapshot_metrics()
        metrics = dict(TurnMetrics().__dict__)
        metrics["state"] = self.current_state
        return metrics

    def _is_running_locked(self) -> bool:
        return self.task is not None and not self.task.done()

    def _rag_enabled(self) -> bool:
        if not bool(getattr(self.config, "rag_enabled", True)):
            return False
        retriever = getattr(self.orchestrator, "retriever", None)
        if retriever is not None:
            if bool(getattr(retriever, "loaded", False)):
                return bool(getattr(retriever, "available", False))
            return (PROJECT_DIR / self.config.rag_index_file).exists() and (
                PROJECT_DIR / self.config.rag_metadata_file
            ).exists()
        return (PROJECT_DIR / self.config.rag_index_file).exists() and (
            PROJECT_DIR / self.config.rag_metadata_file
        ).exists()


def parse_frontend_origins() -> list[str]:
    raw = os.getenv("V2V_FRONTEND_ORIGINS")
    if not raw:
        return list(DEFAULT_FRONTEND_ORIGINS)
    origins = [item.strip() for item in raw.replace(";", ",").split(",")]
    return [origin for origin in origins if origin]


event_bus = EventBus()
controller = SystemController(event_bus)


@asynccontextmanager
async def lifespan(app: FastAPI):
    event_bus.bind_loop(asyncio.get_running_loop())
    try:
        yield
    finally:
        await controller.stop()
        await event_bus.close()


app = FastAPI(title="Arabic V2V Assistant API", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_frontend_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
api_router = APIRouter()


@api_router.get("/health")
async def health() -> Dict[str, bool]:
    return {"ok": True}


@api_router.get("/status")
async def status() -> Dict[str, Any]:
    return await controller.status()


@api_router.get("/metrics")
async def metrics() -> Dict[str, Any]:
    return await controller.metrics()


@api_router.get("/config")
async def config() -> Dict[str, Any]:
    return controller.safe_config()


@api_router.post("/system/start")
async def system_start() -> Dict[str, Any]:
    return await controller.start()


@api_router.post("/system/stop")
async def system_stop() -> Dict[str, Any]:
    return await controller.stop()


@api_router.post("/system/restart")
async def system_restart() -> Dict[str, Any]:
    return await controller.restart()


@api_router.post("/system/interrupt")
async def system_interrupt() -> Dict[str, Any]:
    return await controller.interrupt()


@api_router.post("/turn/text")
async def turn_text(request: TextTurnRequest) -> Dict[str, Any]:
    try:
        return await controller.submit_text_turn(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        event_bus.publish_threadsafe({"type": "error", "message": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@api_router.post("/turn/text/async", status_code=202)
async def turn_text_async(request: TextTurnRequest) -> Dict[str, Any]:
    try:
        return await controller.submit_text_turn_background(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        event_bus.publish_threadsafe({"type": "error", "message": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@api_router.websocket("/ws/events")
async def websocket_events(websocket: WebSocket) -> None:
    await event_bus.connect(websocket)
    try:
        await websocket.send_json({"type": "status", "status": await controller.status()})
        await websocket.send_json({"type": "metric", "metrics": await controller.metrics()})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await event_bus.disconnect(websocket)


app.include_router(api_router)
app.include_router(api_router, prefix="/api")


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_react_app(full_path: str) -> FileResponse:
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")

    if not FRONTEND_DIST_DIR.exists():
        raise HTTPException(status_code=404, detail="React build not found. Run `npm run build` in ./react.")

    requested_file = (FRONTEND_DIST_DIR / full_path).resolve()
    try:
        requested_file.relative_to(FRONTEND_DIST_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Static file not found.") from exc

    if requested_file.is_file():
        return FileResponse(requested_file)

    index_file = FRONTEND_DIST_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)

    raise HTTPException(status_code=404, detail="React build not found. Run `npm run build` in ./react.")
