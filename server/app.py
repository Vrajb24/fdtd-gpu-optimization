"""
FastAPI server: runs the simulation next to the GPU, streams frames to
the browser over a WebSocket.

Run:   uvicorn server.app:app --host 0.0.0.0 --port 8000
Open:  http://<server>:8000/

Protocol (one client == one simulation):
  client -> server: JSON text messages
      {"cmd": "start", "config": {...SimConfig fields...},
       "pec_mask_b64": "<optional base64 uint8 nx*ny>"}
      {"cmd": "pause"} {"cmd": "resume"} {"cmd": "stop"}
      {"cmd": "field", "name": "Ez" | "Hx" | "Hy"}
  server -> client:
      binary frames:  16-byte header (int32 step, int32 nx, int32 ny,
                      float32 scale) + nx*ny uint8 field data
      JSON text:      {"type": "status"|"energy"|"done"|"error", ...}

Design: the step loop runs in a worker thread (GPU kernels release the
GIL), `steps_per_frame` physics steps per streamed frame, one small
device->host copy per frame. The simulation never waits on the client
render — frames are just snapshots of wherever the device state is.
"""

import asyncio
import base64
import sys
import struct
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fdtd import SimConfig, Simulation, device_info  # noqa: E402
from fdtd.compat import IncompatibleConfigError, check_compatibility  # noqa: E402
from fdtd.grid import Grid  # noqa: E402
from fdtd.scenes import SCENES, build_scene  # noqa: E402
from fdtd.solvers import available_solvers  # noqa: E402
from fdtd.sources import SOURCE_TYPES  # noqa: E402

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

app = FastAPI(title="fdtd-sim")


@app.get("/")
def index():
    return FileResponse(FRONTEND)


@app.get("/api/info")
def info():
    return {**device_info(), "solvers": available_solvers(),
            "scenes": sorted(SCENES), "sources": sorted(SOURCE_TYPES)}


def _build_materials(cfg: SimConfig, pec_mask_b64: str | None):
    grid = Grid(nx=cfg.nx, ny=cfg.ny, dx=cfg.dx, dy=cfg.dy,
                courant=cfg.courant)
    materials = build_scene(cfg.scene, grid)
    if pec_mask_b64:
        raw = np.frombuffer(base64.b64decode(pec_mask_b64), dtype=np.uint8)
        materials.set_pec_mask(raw.reshape(cfg.nx, cfg.ny).astype(bool))
    return materials


def build_simulation(config: dict, pec_mask_b64: str | None) -> Simulation:
    cfg = SimConfig.from_dict(config)
    return Simulation(cfg, materials=_build_materials(cfg, pec_mask_b64))


@app.post("/api/check")
async def check(body: dict):
    """Live compatibility check for the UI (no simulation constructed)."""
    cfg = SimConfig.from_dict(body.get("config", {}))
    try:
        materials = _build_materials(cfg, body.get("pec_mask_b64"))
        issues = check_compatibility(cfg, materials)
        return {"issues": [i.to_dict() for i in issues]}
    except Exception as e:  # bad grid size etc.
        return {"issues": [{"severity": "error", "code": "config",
                            "message": str(e)}]}


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.sim: Simulation | None = None
        self.running = False
        self.field = "Ez"
        self.steps_per_frame = 8

    async def send_frame(self):
        data, (fx, fy), scale = self.sim.frame_u8(self.field)
        header = struct.pack("<iiif", self.sim.step_index, fx, fy, scale)
        await self.ws.send_bytes(header + data)

    async def send_energy(self):
        steps, e = self.sim.energy.values()
        tail_s, tail_e = steps[-200:], e[-200:]
        await self.ws.send_json({
            "type": "energy",
            "steps": tail_s.tolist(),
            "values": tail_e.tolist(),
        })

    async def run_loop(self):
        loop = asyncio.get_running_loop()
        sim = self.sim
        frames_since_energy = 0
        while self.running and sim.step_index < sim.config.n_steps:
            n = min(self.steps_per_frame,
                    sim.config.n_steps - sim.step_index)
            # GPU/NumPy work off the event loop; frames stream as ready.
            await loop.run_in_executor(None, sim.advance, n)
            await self.send_frame()
            frames_since_energy += 1
            if frames_since_energy >= 10:
                await self.send_energy()
                frames_since_energy = 0
        if self.running:  # finished, not paused/stopped
            await self.send_energy()
            await self.ws.send_json(
                {"type": "done", "step": sim.step_index}
            )
            self.running = False

    async def handle(self, msg: dict):
        cmd = msg.get("cmd")
        if cmd == "start":
            self.running = False  # cancel any previous loop
            try:
                self.sim = build_simulation(
                    msg.get("config", {}), msg.get("pec_mask_b64")
                )
            except IncompatibleConfigError as e:
                await self.ws.send_json({
                    "type": "error",
                    "issues": [i.to_dict() for i in e.issues],
                })
                return
            self.field = msg.get("field", "Ez")
            self.steps_per_frame = int(msg.get("steps_per_frame", 8))
            await self.ws.send_json(
                {"type": "status", "state": "running", **self.sim.info()}
            )
            self.running = True
            asyncio.create_task(self.run_loop())
        elif cmd == "pause":
            self.running = False
            await self.ws.send_json({"type": "status", "state": "paused"})
        elif cmd == "resume" and self.sim is not None:
            if not self.running:
                self.running = True
                asyncio.create_task(self.run_loop())
            await self.ws.send_json({"type": "status", "state": "running"})
        elif cmd == "stop":
            self.running = False
            self.sim = None
            await self.ws.send_json({"type": "status", "state": "idle"})
        elif cmd == "field":
            self.field = msg.get("name", "Ez")
            if self.sim is not None and not self.running:
                await self.send_frame()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = Session(ws)
    try:
        while True:
            msg = await ws.receive_json()
            await session.handle(msg)
    except WebSocketDisconnect:
        session.running = False
