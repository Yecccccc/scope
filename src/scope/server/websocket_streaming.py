"""WebSocket-based video streaming as a TCP fallback for WebRTC.

This module provides an alternative transport when UDP/STUN/TURN are blocked
or unreliable (typical for behind-NAT/restricted networks where ICE fails).

Design
------
- One WebSocket connection per session.
- The first message from the client is a JSON text frame containing the same
  ``initialParameters`` payload used by ``/api/v1/webrtc/offer`` (graph,
  pipeline_ids, prompts, etc.). The graph **may** include ``source`` nodes —
  in that case the client is expected to upload video frames as binary
  WebSocket messages so the pipeline can run video2video.
- The server reuses :class:`FrameProcessor` to drive the pipeline graph, then
  reads frames from each sink node, encodes them to JPEG with PIL and pushes
  them to the client as binary frames prefixed by an 8-byte header.

Wire format (binary frames)
---------------------------

    [1 byte msg_type][1 byte index][2 bytes flags][4 bytes payload_len][payload...]

Server -> client
    msg_type = 0x01 -> JPEG video frame for a sink node.
                       index = sink index (see ``stream_started.sinks``).

Client -> server
    msg_type = 0x10 -> JPEG video frame uploaded for a source node.
                       index = source index (see ``stream_started.sources``).

Text frames carry control / parameter / notification messages encoded as JSON
(symmetric to the WebRTC data channel messages).

Verbose logging
---------------
Every meaningful state transition is logged at INFO level so users can debug
connection failures purely from the server log (no DevTools required).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import struct
import time
import uuid
from collections import deque
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
from av import VideoFrame
from fastapi import WebSocket, WebSocketDisconnect
from PIL import Image

from scope.core.nodes.registry import NodeRegistry

from .frame_processor import FrameProcessor
from .media_packets import ensure_video_packet

if TYPE_CHECKING:
    from .pipeline_manager import PipelineManager
    from .tempo_sync import TempoSync
    from .webrtc import WebRTCManager


logger = logging.getLogger(__name__)


def _summarize_param_payload(payload: dict) -> str:
    """Compact one-line summary of a parameter-update payload for logging.

    Highlights the fields most relevant to debugging "my prompt didn't take
    effect": prompts text (truncated), node_id routing, and quantize flags.
    """
    keys = list(payload.keys())
    parts: list[str] = []

    prompts = payload.get("prompts")
    if isinstance(prompts, list):
        texts: list[str] = []
        for p in prompts:
            if isinstance(p, dict):
                t = p.get("text") or p.get("prompt") or ""
            else:
                t = str(p)
            t = (t or "").strip().replace("\n", " ")
            if len(t) > 60:
                t = t[:60] + "…"
            texts.append(t)
        parts.append(f"prompts({len(prompts)})={texts!r}")
    elif prompts is not None:
        parts.append(f"prompts={prompts!r}")

    if "node_id" in payload:
        parts.append(f"node_id={payload.get('node_id')!r}")
    if payload.get("_quantized"):
        parts.append("_quantized=1")
    if "paused" in payload:
        parts.append(f"paused={payload.get('paused')}")

    parts.append(f"keys={keys}")
    return " ".join(parts)


class _WSPCStub:
    """Minimal aiortc-PeerConnection stand-in for WS sessions.

    The recording HTTP endpoints in ``app.py`` and bookkeeping in
    :class:`WebRTCManager` reach into ``session.pc.connectionState`` to
    decide whether a session is alive. WS sessions don't have a real
    PeerConnection, so we expose just the one attribute everything cares
    about. ``"connected"`` while alive, ``"closed"`` after teardown — that
    keeps ``get_active_session_count`` and the manager's broadcast loops
    happy without inventing aiortc state semantics we don't need.
    """

    def __init__(self) -> None:
        self.connectionState = "connected"

    def close(self) -> None:
        self.connectionState = "closed"


# ---- Wire-format constants ----
# Server -> client
_MSG_VIDEO_JPEG = 0x01
# Client -> server
_MSG_INPUT_VIDEO_JPEG = 0x10

_HEADER_FMT = "!BBHI"  # msg_type, index, flags, payload_len
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


def _encode_jpeg(rgb_array: np.ndarray, quality: int = 75) -> bytes:
    """Encode an RGB ndarray to JPEG bytes using Pillow."""
    img = Image.fromarray(rgb_array, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _decode_jpeg_to_rgb(jpeg_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes to a uint8 RGB ndarray (HxWx3)."""
    img = Image.open(io.BytesIO(jpeg_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _parse_graph_node_ids_by_type(
    initial_parameters: dict, node_type: str
) -> list[str]:
    """Extract every node id of *node_type* from the graph (declaration order)."""
    out: list[str] = []
    graph_data = initial_parameters.get("graph") or {}
    for node in graph_data.get("nodes", []) or []:
        if isinstance(node, dict) and node.get("type") == node_type:
            out.append(node["id"])
    return out


class WebSocketStreamSession:
    """A single client streaming session over WebSocket."""

    # Hard cap for the in-flight seq deque. Only acts as a memory safety
    # net; the pairing logic on the sink side eagerly drains older entries
    # (see _pump_sink) so this should never be reached in practice.
    _INFLIGHT_MAXLEN: int = 512

    def __init__(
        self,
        ws: WebSocket,
        pipeline_manager: PipelineManager,
        tempo_sync: TempoSync | None = None,
        webrtc_manager: "WebRTCManager | None" = None,
    ):
        self.id = str(uuid.uuid4())
        self.ws = ws
        self.pipeline_manager = pipeline_manager
        self.tempo_sync = tempo_sync
        # Optional reference to the global WebRTCManager. When provided,
        # this session registers itself in ``webrtc_manager.sessions`` so the
        # HTTP recording endpoints (``/api/v1/recordings/...``) can find it
        # by ``session_id`` exactly like a WebRTC session. The recording
        # endpoints only need ``session.frame_processor`` (for graph record
        # nodes) and ``session.pc.connectionState``; the other Session
        # fields (video_track, relay, recording_manager, ...) stay None,
        # which the endpoints already handle gracefully.
        self.webrtc_manager: "WebRTCManager | None" = webrtc_manager
        self.frame_processor: FrameProcessor | None = None
        # ---- Session-shape fields the rest of the server code expects ----
        # Recording endpoints + WebRTCManager helpers read these directly.
        # Setting them here once means we don't have to special-case WS
        # sessions in app.py — the existing field checks (e.g.
        # ``session.recording_manager``, ``session.video_track``) already
        # produce the right errors when these are None.
        self.pc = _WSPCStub()
        self.video_track = None
        self.audio_track = None
        self.relay = None
        self.recording_manager = None
        self.user_id = None
        self.connection_id = None
        self.connection_info = None
        self.notification_sender = None
        self.additional_tracks: list = []
        self.input_handlers: list = []
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._sink_ids: list[str] = []
        self._source_ids: list[str] = []
        # Default config — can be overridden by the client's init message.
        # Bumped from 15 → 30 to reduce sink-queue dwell time: the pump
        # tick period is 1/fps_target, so a chunk of N frames pushed by
        # the pipeline drains in N / fps_target seconds. Pipeline GPU
        # output rate is the actual upper bound (~6 fps for nfpb=2),
        # so 30 is effectively "don't throttle" — the queue stays nearly
        # empty and last-frame latency [3] = chunk_size / 30 instead of
        # chunk_size / 15. See optimization_attempts.md §6 e2e breakdown.
        self.fps_target: float = 30.0
        self.jpeg_quality: int = 75
        self._pump_tasks: list[asyncio.Task] = []
        # Captured in run() so worker threads (FrameProcessor's
        # notification_callback fires from such a thread) can schedule
        # coroutines safely.
        self._loop: asyncio.AbstractEventLoop | None = None
        # Stats for upstream (client -> server) frame ingestion.
        self._upstream_frames: int = 0
        self._upstream_bytes: int = 0
        self._upstream_last_log = time.monotonic()
        # Synthetic PTS counter for uploaded frames (each source node has its
        # own monotonic counter so packets carry a sensible timestamp).
        self._upstream_pts: dict[str, int] = {}
        # In-flight seqs awaiting echo back to the client.
        #
        # Two complementary uses:
        #   1. Latency fallback: when the pipeline drops PTS (some local
        #      paths construct fresh VideoPackets with empty
        #      ``MediaTimestamp``), ``_pump_sink`` falls back to
        #      ``popleft`` to pair the OLDEST queued upstream seq with
        #      this output. This measures real capture-to-display delay
        #      (input-queue dwell + chunk time).
        #   2. Backlog diagnostic: ``len(self._inflight_seqs)`` in the
        #      echo log == approximate ``frames_uploaded - frames_emitted``,
        #      i.e. how far the server is behind the client. To keep this
        #      meaningful even when PTS transits successfully, we ALSO
        #      ``popleft`` one entry on every emitted frame in the
        #      PTS-success branch (see ``_pump_sink``). Without that
        #      symmetric drain, the deque would grow monotonically and
        #      mask the real bottleneck.
        #
        # Append discipline: only seqs that successfully entered the
        # pipeline input queue (``put_to_source`` returned True) are
        # appended — frames dropped at ingest must not inflate backlog.
        #
        # Bounded by ``_INFLIGHT_MAXLEN`` so a runaway client cannot
        # blow up memory; oldest entries are evicted by the deque when
        # the cap is hit (a coarse drop signal — latency for evicted
        # seqs is silently lost, but ``maxlen=512`` is well above any
        # realistic backlog).
        self._inflight_seqs: deque[int] = deque(maxlen=self._INFLIGHT_MAXLEN)

    # ============================== lifecycle ==============================
    async def run(self) -> None:
        """Main entry point: handshake, then pump frames + handle messages."""
        peer = getattr(self.ws, "client", None)
        logger.info(f"[WS] Accepting connection: session={self.id} peer={peer}")
        try:
            await self.ws.accept()
        except Exception as e:
            logger.exception(f"[WS] accept() failed for session={self.id}: {e}")
            return
        self._loop = asyncio.get_running_loop()
        logger.info(f"[WS] Accepted: session={self.id} peer={peer}")

        # ---- Receive init message ----
        try:
            init_msg = await self.ws.receive_text()
        except WebSocketDisconnect as e:
            logger.warning(
                f"[WS] Client disconnected before sending init: "
                f"session={self.id} code={e.code} reason={e.reason!r}"
            )
            return
        except Exception as e:
            logger.exception(
                f"[WS] Failed to receive init message: session={self.id} err={e}"
            )
            await self._safe_close(code=1011, reason="init recv failed")
            return

        try:
            initial_parameters = json.loads(init_msg)
            if not isinstance(initial_parameters, dict):
                raise ValueError("init message must be a JSON object")
        except Exception as e:
            logger.error(
                f"[WS] Bad init message (len={len(init_msg)}): session={self.id} "
                f"err={e}"
            )
            await self._send_text({"type": "error", "message": f"bad init: {e}"})
            await self._safe_close(code=1008, reason="invalid init")
            return

        # Optional client tunables
        if "fps" in initial_parameters:
            try:
                self.fps_target = float(initial_parameters["fps"])
            except (TypeError, ValueError):
                pass
        if "jpeg_quality" in initial_parameters:
            try:
                self.jpeg_quality = int(initial_parameters["jpeg_quality"])
            except (TypeError, ValueError):
                pass

        pipeline_ids = initial_parameters.get("pipeline_ids", []) or []
        input_mode = initial_parameters.get("input_mode")
        graph_data = initial_parameters.get("graph") or {}
        n_graph_nodes = len(graph_data.get("nodes", []) or [])
        n_graph_edges = len(graph_data.get("edges", []) or [])
        logger.info(
            f"[WS] init params: session={self.id} pipeline_ids={pipeline_ids} "
            f"input_mode={input_mode} graph_nodes={n_graph_nodes} "
            f"graph_edges={n_graph_edges} fps_target={self.fps_target} "
            f"jpeg_quality={self.jpeg_quality}"
        )

        # Re-key pipelines under their graph node id (mirrors webrtc.py).
        try:
            self._rekey_pipelines(initial_parameters)
        except Exception as e:
            logger.exception(f"[WS] _rekey_pipelines failed: {e}")
            await self._send_text(
                {"type": "error", "message": f"rekey failed: {e}"}
            )
            await self._safe_close(code=1011, reason="rekey failed")
            return

        # ---- Validate produced kinds ----
        try:
            produces_video = NodeRegistry.chain_produces_video(pipeline_ids)
            produces_audio = NodeRegistry.chain_produces_audio(pipeline_ids)
        except Exception as e:
            logger.exception(f"[WS] chain_produces_* check failed: {e}")
            await self._send_text(
                {"type": "error", "message": f"pipeline check failed: {e}"}
            )
            await self._safe_close(code=1011, reason="pipeline check failed")
            return

        if not produces_video:
            msg = (
                "Selected pipeline(s) do not produce video; the WebSocket "
                "transport only supports video output."
            )
            logger.warning(f"[WS] {msg} session={self.id}")
            await self._send_text({"type": "error", "message": msg})
            await self._safe_close(code=1003, reason="no video output")
            return

        # ---- Discover sinks / sources from graph ----
        self._sink_ids = _parse_graph_node_ids_by_type(initial_parameters, "sink")
        if not self._sink_ids:
            self._sink_ids = ["__primary__"]
        self._source_ids = _parse_graph_node_ids_by_type(
            initial_parameters, "source"
        )

        logger.info(
            f"[WS] graph topology: session={self.id} "
            f"sinks={self._sink_ids} sources={self._source_ids}"
        )

        # ---- Build the FrameProcessor ----
        try:
            self.frame_processor = FrameProcessor(
                pipeline_manager=self.pipeline_manager,
                initial_parameters=initial_parameters,
                notification_callback=self._notification_callback,
                session_id=self.id,
                tempo_sync=self.tempo_sync,
            )
            self.frame_processor.set_expected_kinds(
                video=True,
                audio=False,  # WS transport does not carry audio
            )
            self.frame_processor.start()
        except Exception as e:
            logger.exception(
                f"[WS] FrameProcessor start failed: session={self.id} err={e}"
            )
            await self._send_text(
                {"type": "error", "message": f"frame processor failed: {e}"}
            )
            await self._safe_close(code=1011, reason="frame processor failed")
            return
        logger.info(f"[WS] FrameProcessor started for session {self.id}")

        # ---- Register with WebRTCManager so HTTP recording endpoints
        # ---- (which look up sessions by id via webrtc_manager.get_session)
        # ---- can drive graph record nodes for this WS session.
        # ----
        # ---- We only register *after* frame_processor.start() succeeds —
        # ---- before that, recording endpoints would see a half-built
        # ---- session with no sink_manager and would 500 on lookup.
        if self.webrtc_manager is not None:
            try:
                self.webrtc_manager.sessions[self.id] = self  # type: ignore[assignment]
                logger.info(
                    f"[WS] Registered session {self.id} with WebRTCManager "
                    f"(recording HTTP endpoints can now find it)"
                )
            except Exception as e:
                # Registration failure must not abort streaming — recording
                # is a secondary feature. Just log loudly so we know.
                logger.warning(
                    f"[WS] Failed to register session with WebRTCManager: {e}"
                )

        # ---- Hand back transport metadata to client ----
        await self._send_text(
            {
                "type": "stream_started",
                "session_id": self.id,
                "sinks": [
                    {"index": i, "node_id": sid}
                    for i, sid in enumerate(self._sink_ids)
                ],
                "sources": [
                    {"index": i, "node_id": sid}
                    for i, sid in enumerate(self._source_ids)
                ],
                "fps": self.fps_target,
                "produces_audio": produces_audio,
                "expects_input_video": bool(self._source_ids),
            }
        )

        # ---- Spawn pump tasks (one per sink) ----
        loop = asyncio.get_running_loop()
        for idx, sink_id in enumerate(self._sink_ids):
            self._pump_tasks.append(
                loop.create_task(
                    self._pump_sink(idx, sink_id),
                    name=f"ws-pump-{self.id}-{idx}",
                )
            )

        # ---- Receive loop (text params + binary upload frames) ----
        try:
            await self._recv_loop()
        finally:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Mark the stub PC as closed before unregistering so anything that
        # peeks at session.pc.connectionState during teardown sees the
        # right state.
        try:
            self.pc.close()
        except Exception:
            pass
        # Unregister from WebRTCManager so the recording endpoints stop
        # finding this session id immediately. We don't call
        # ``remove_session`` (which awaits .close() and triggers events) —
        # we're already inside our own close path.
        if self.webrtc_manager is not None:
            try:
                self.webrtc_manager.sessions.pop(self.id, None)
            except Exception:
                pass
        for task in self._pump_tasks:
            task.cancel()
        for task in self._pump_tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._pump_tasks.clear()
        if self.frame_processor is not None:
            try:
                self.frame_processor.stop()
            except Exception as e:
                logger.warning(f"[WS] frame_processor.stop() failed: {e}")
            self.frame_processor = None
        await self._safe_close()
        logger.info(
            f"[WS] Session {self.id} closed "
            f"upstream_frames={self._upstream_frames} "
            f"upstream_bytes={self._upstream_bytes}"
        )

    # ============================ send helpers =============================
    async def _send_text(self, payload: dict) -> None:
        if self._closed:
            return
        try:
            async with self._send_lock:
                await self.ws.send_text(json.dumps(payload))
        except Exception as e:
            logger.debug(f"[WS] send_text failed: {e}")
            self._closed = True

    async def _send_video_jpeg(
        self, sink_idx: int, jpeg_bytes: bytes, seq: int = 0
    ) -> None:
        if self._closed:
            return
        if len(jpeg_bytes) > 0xFFFFFFFF:
            logger.warning("[WS] JPEG too large, dropping frame")
            return
        header = struct.pack(
            _HEADER_FMT,
            _MSG_VIDEO_JPEG,
            sink_idx & 0xFF,
            seq & 0xFFFF,  # carry the upstream seq back so the client can
                           # match this output frame to its capture timestamp
                           # for end-to-end latency measurement.
            len(jpeg_bytes),
        )
        try:
            async with self._send_lock:
                await self.ws.send_bytes(header + jpeg_bytes)
        except Exception as e:
            logger.debug(f"[WS] send_bytes failed: {e}")
            self._closed = True

    async def _safe_close(
        self, code: int = 1000, reason: str = ""
    ) -> None:  # pragma: no cover
        try:
            await self.ws.close(code=code, reason=reason)
        except Exception:
            pass

    # ============================== recv loop ==============================
    async def _recv_loop(self) -> None:
        while not self._closed:
            try:
                message = await self.ws.receive()
            except WebSocketDisconnect as e:
                logger.info(
                    f"[WS] client disconnected: session={self.id} "
                    f"code={e.code} reason={e.reason!r}"
                )
                return
            except Exception as e:
                logger.warning(f"[WS] recv error: session={self.id} err={e}")
                return

            mtype = message.get("type")
            if mtype == "websocket.disconnect":
                logger.info(f"[WS] websocket.disconnect: session={self.id}")
                return
            if mtype != "websocket.receive":
                continue

            text = message.get("text")
            data = message.get("bytes")
            if text is not None:
                await self._handle_text(text)
            elif data is not None:
                await self._handle_binary(data)

    async def _handle_text(self, text: str) -> None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("[WS] received non-JSON text frame, ignoring")
            return
        if not isinstance(payload, dict):
            return

        ptype = payload.get("type")
        if ptype == "ping":
            await self._send_text({"type": "pong", "t": payload.get("t")})
            return
        if ptype == "pause":
            # Legacy explicit-pause envelope. Kept for back-compat with any
            # client that wraps pause as a typed message.
            if self.frame_processor is not None:
                self.frame_processor.paused = bool(payload.get("paused", False))
            return

        # Default: treat as a parameter update (same shape as the WebRTC
        # data-channel messages). The handling below mirrors
        # ``webrtc.on_data_channel_message`` so the two transports are
        # behaviorally identical from the user's perspective.
        if self.frame_processor is None:
            return

        try:
            # 1) ``paused`` is applied immediately, *before* any quantized
            #    scheduling, so play/pause is never delayed by beat-sync.
            #    The WebRTC code path also pokes ``session.video_track.pause``
            #    here; WS sessions don't have a video track (frames are
            #    pulled directly from the FrameProcessor sinks), so we just
            #    set the flag the pump loops read.
            if "paused" in payload:
                self.frame_processor.paused = bool(payload["paused"])

            # Diagnostic: log every parameter-update payload that reaches
            # the WS handler so users debugging "my prompt didn't take
            # effect" can confirm the message actually made it server-side
            # (and with what content) before being dispatched downstream.
            logger.info(
                f"[WS] param_update sid={self.id} "
                f"{_summarize_param_payload(payload)}"
            )

            # 2) ``_quantized: true`` means the client wants this update to
            #    apply at the next beat boundary instead of immediately.
            #    Without this branch the flag would leak through into
            #    ``update_parameters`` and get forwarded to pipeline
            #    processors as a stray param — silently breaking prompt
            #    updates whenever the user has Quantize enabled.
            if payload.pop("_quantized", False):
                logger.info(
                    f"[WS] param_update sid={self.id} -> "
                    f"schedule_quantized_update (beat-aligned)"
                )
                self.frame_processor.schedule_quantized_update(payload)
                return

            # 3) Plain (immediate) parameter update.
            logger.info(
                f"[WS] param_update sid={self.id} -> "
                f"update_parameters (immediate)"
            )
            self.frame_processor.update_parameters(payload)
        except Exception as e:
            logger.warning(f"[WS] update_parameters failed: {e}")

    async def _handle_binary(self, data: bytes) -> None:
        """Decode one client->server binary frame and route to its source."""
        if len(data) < _HEADER_SIZE:
            logger.warning(
                f"[WS] binary frame too small: {len(data)} bytes (header={_HEADER_SIZE})"
            )
            return
        msg_type, index, flags, payload_len = struct.unpack(
            _HEADER_FMT, data[:_HEADER_SIZE]
        )
        if _HEADER_SIZE + payload_len > len(data):
            logger.warning(
                f"[WS] truncated binary frame: msg=0x{msg_type:02x} "
                f"index={index} payload_len={payload_len} actual={len(data)}"
            )
            return
        payload = data[_HEADER_SIZE : _HEADER_SIZE + payload_len]

        if msg_type == _MSG_INPUT_VIDEO_JPEG:
            # `flags` is the client-assigned 16-bit sequence number used for
            # end-to-end latency measurement. We forward it as the frame PTS
            # so it (best-effort) flows through the pipeline back to the sink.
            await self._handle_input_video_jpeg(index, payload, seq=flags)
        else:
            logger.warning(
                f"[WS] unknown binary msg type: 0x{msg_type:02x} (len={payload_len})"
            )

    async def _handle_input_video_jpeg(
        self, source_idx: int, jpeg_bytes: bytes, seq: int = 0
    ) -> None:
        if not self._source_ids:
            logger.warning(
                "[WS] received upload frame but graph has no source nodes; "
                "ignoring"
            )
            return
        if source_idx >= len(self._source_ids):
            logger.warning(
                f"[WS] upload frame source_idx={source_idx} out of range "
                f"(have {len(self._source_ids)})"
            )
            return
        if self.frame_processor is None:
            return
        source_node_id = self._source_ids[source_idx]

        try:
            arr = await asyncio.to_thread(_decode_jpeg_to_rgb, jpeg_bytes)
        except Exception as e:
            logger.warning(f"[WS] failed to decode upload JPEG: {e}")
            return

        try:
            video_frame = VideoFrame.from_ndarray(arr, format="rgb24")
            # Use the client-supplied 16-bit `seq` directly as PTS so that —
            # if the pipeline preserves timestamps end-to-end — we can echo
            # the same value back on the output side and the client can
            # compute capture-to-display latency precisely.
            #
            # We still keep a monotonic fallback counter for the upstream
            # stats / diagnostics path; both are harmless to maintain.
            self._upstream_pts[source_node_id] = (
                self._upstream_pts.get(source_node_id, 0) + 1
            )
            video_frame.pts = int(seq) & 0xFFFF
            video_frame.time_base = Fraction(1, 1)
            # TEMP DEBUG
            if seq % 30 == 1:
                logger.info(
                    f"[WS DBG] upstream set: source={source_node_id} "
                    f"seq={seq} pts={video_frame.pts} "
                    f"time_base={video_frame.time_base}"
                )
        except Exception as e:
            logger.warning(f"[WS] VideoFrame.from_ndarray failed: {e}")
            return

        try:
            ok = await asyncio.to_thread(
                self.frame_processor.put_to_source,
                video_frame,
                source_node_id,
            )
        except Exception as e:
            logger.exception(f"[WS] put_to_source failed: {e}")
            return

        # Only track seqs that actually made it into the pipeline input
        # queue. Frames dropped by put_nowait (queue full when client
        # uploads faster than the pipeline can drain) must NOT enter
        # ``_inflight_seqs`` — under the FIFO ``popleft`` pairing in
        # ``_pump_sink``, including dropped seqs would make the latency
        # metric report the wait-then-drop time of frames the pipeline
        # never saw, which is meaningless for user-perceived delay.
        if ok and seq:
            self._inflight_seqs.append(int(seq) & 0xFFFF)

        if not ok:
            logger.debug(
                f"[WS] put_to_source returned False source={source_node_id}"
            )

        self._upstream_frames += 1
        self._upstream_bytes += len(jpeg_bytes)
        now = time.monotonic()
        if now - self._upstream_last_log >= 5.0:
            logger.info(
                f"[WS] upload stats session={self.id} "
                f"frames={self._upstream_frames} "
                f"bytes={self._upstream_bytes}"
            )
            self._upstream_last_log = now

    # =============================== pump =================================
    async def _pump_sink(self, sink_idx: int, sink_id: str) -> None:
        """Read packets from a sink and push them as JPEGs at fps_target."""
        assert self.frame_processor is not None
        fp = self.frame_processor
        period = 1.0 / max(self.fps_target, 1.0)
        next_deadline = time.monotonic()
        first_frame_emitted = False
        consecutive_errors = 0
        # Cache the most recently encoded JPEG per sink so we can re-emit it
        # while paused without re-running the pipeline. Mirrors
        # ``QueueVideoTrack._last_frame`` which freezes WebRTC output by
        # repeating the last decoded VideoFrame.
        last_jpeg_bytes: bytes | None = None
        last_seq_out: int = 0
        try:
            while not self._closed:
                # Pace by wall clock so we don't flood the WS.
                now = time.monotonic()
                if now < next_deadline:
                    await asyncio.sleep(next_deadline - now)
                next_deadline = max(time.monotonic(), next_deadline) + period

                # Honour the same pause semantics as WebRTC: don't pull a
                # new frame from FrameProcessor; instead re-send the last
                # encoded JPEG so the client preview freezes on the last
                # rendered frame and the GPU pipeline goes idle. This is
                # what users mean by "stop generating" when they hit the
                # play/pause toggle.
                if fp.paused:
                    if last_jpeg_bytes is not None:
                        await self._send_video_jpeg(
                            sink_idx, last_jpeg_bytes, seq=last_seq_out
                        )
                    continue

                try:
                    if sink_id == "__primary__":
                        packet = fp.get_packet()
                    else:
                        packet = fp.get_packet_from_sink(sink_id)
                except Exception as e:
                    consecutive_errors += 1
                    logger.warning(f"[WS] get_packet error ({sink_id}): {e}")
                    if consecutive_errors > 30:
                        return
                    await asyncio.sleep(0.05)
                    continue

                consecutive_errors = 0
                if packet is None:
                    # No frame yet — try again on the next tick.
                    continue

                try:
                    packet = ensure_video_packet(packet)
                    tensor = packet.tensor
                    # Squeeze a possible leading batch dim (matches QueueVideoTrack).
                    if tensor.dim() == 4 and tensor.shape[0] == 1:
                        tensor = tensor.squeeze(0)
                    if tensor.is_cuda:
                        tensor = tensor.cpu()
                    arr = tensor.numpy()
                    if arr.dtype != np.uint8:
                        arr = np.clip(arr, 0, 255).astype(np.uint8)
                    if arr.ndim != 3 or arr.shape[2] != 3:
                        logger.warning(f"[WS] unexpected frame shape {arr.shape}")
                        continue
                    jpeg_bytes = await asyncio.to_thread(
                        _encode_jpeg, arr, self.jpeg_quality
                    )
                    # Echo back the upstream-supplied 16-bit seq (carried by
                    # PTS when time_base==1) so the client can match this
                    # output JPEG to the camera capture timestamp it stamped
                    # on the upload side. 0 means "no match available".
                    seq_out = 0
                    seq_source = "none"
                    try:
                        ts = packet.timestamp
                        if (
                            ts is not None
                            and ts.is_valid
                            and ts.time_base == Fraction(1, 1)
                            and ts.pts is not None
                        ):
                            seq_out = int(ts.pts) & 0xFFFF
                            seq_source = "pipeline_ts"
                    except Exception:
                        seq_out = 0
                    # PTS-through-pipeline fallback: most local pipelines
                    # construct fresh VideoPackets without timestamps, so
                    # the block above produces 0.
                    #
                    # Semantics: pair this output with the OLDEST queued
                    # upstream seq (FIFO via popleft). This measures the
                    # real capture-to-display delay including the time
                    # the frame spent waiting in the input queue when
                    # client upload fps > pipeline processing fps.
                    if seq_out == 0 and self._inflight_seqs:
                        seq_out = self._inflight_seqs.popleft()
                        seq_source = "deque_fallback"
                    elif seq_source == "pipeline_ts" and self._inflight_seqs:
                        # PTS already gave us an accurate seq for the
                        # client; still drain one entry so the deque
                        # length stays a faithful "uploaded - emitted"
                        # backlog gauge instead of growing forever.
                        self._inflight_seqs.popleft()
                    # TEMP DEBUG: trace why client sees seq=0. Remove once verified.
                    if not first_frame_emitted or self._upstream_frames % 30 == 0:
                        logger.info(
                            f"[WS DBG] echo sink={sink_id} seq_out={seq_out} "
                            f"src={seq_source} "
                            f"inflight_remaining={len(self._inflight_seqs)}"
                        )
                except Exception as e:
                    logger.warning(f"[WS] encode error ({sink_id}): {e}")
                    continue

                if not first_frame_emitted:
                    first_frame_emitted = True
                    logger.info(
                        f"[WS] first sink frame emitted: session={self.id} "
                        f"sink={sink_id} idx={sink_idx} bytes={len(jpeg_bytes)}"
                    )
                    try:
                        fp.notify_first_video_packet()
                    except Exception:
                        pass

                await self._send_video_jpeg(sink_idx, jpeg_bytes, seq=seq_out)
                # Cache for paused-state replay (WebRTC parity).
                last_jpeg_bytes = jpeg_bytes
                last_seq_out = seq_out
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[WS] pump_sink crashed ({sink_id}): {e}")

    # ============================== helpers ================================
    def _rekey_pipelines(self, initial_parameters: dict) -> None:
        """Match webrtc.py: re-register pipelines under their graph node id."""
        graph_data = initial_parameters.get("graph")
        if not (graph_data and isinstance(graph_data, dict)):
            return
        original_instances: dict[str, Any] = {}
        for node in graph_data.get("nodes", []):
            if node.get("type") == "pipeline" and node.get("pipeline_id"):
                pid = node["pipeline_id"]
                if pid not in original_instances:
                    try:
                        original_instances[pid] = (
                            self.pipeline_manager.get_pipeline_by_id(pid)
                        )
                    except Exception:
                        pass
        for node in graph_data.get("nodes", []):
            if node.get("type") == "pipeline" and node.get("pipeline_id"):
                pid = node["pipeline_id"]
                if pid in original_instances:
                    self.pipeline_manager.set_pipeline_instance(
                        node["id"], original_instances[pid]
                    )
                    logger.info(
                        f"[WS] Re-keyed pipeline {pid} as {node['id']} for graph"
                    )

    def _notification_callback(self, message: dict) -> None:
        """Forward FrameProcessor notifications to the client as JSON.

        Called from FrameProcessor's worker thread — must be thread-safe.
        """
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self._send_text(message))
            )
        except RuntimeError:
            # Loop closed
            pass


async def handle_websocket_stream(
    ws: WebSocket,
    pipeline_manager: PipelineManager,
    tempo_sync: TempoSync | None = None,
    webrtc_manager: "WebRTCManager | None" = None,
) -> None:
    """FastAPI endpoint entry point — wraps a single :class:`WebSocketStreamSession`."""
    session = WebSocketStreamSession(
        ws,
        pipeline_manager,
        tempo_sync,
        webrtc_manager=webrtc_manager,
    )
    try:
        await session.run()
    except WebSocketDisconnect as e:
        logger.info(
            f"[WS] WebSocketDisconnect inside run(): session={session.id} "
            f"code={e.code} reason={e.reason!r}"
        )
    except Exception as e:
        logger.exception(f"[WS] unhandled session error: {e}")
    finally:
        await session.close()
