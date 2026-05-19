/**
 * WebSocket-based video streaming hook (TCP fallback for WebRTC).
 *
 * Use when ICE/STUN/TURN can't establish a UDP path. The backend pushes
 * JPEG frames over a single WebSocket; this hook decodes them onto a
 * <canvas> and exposes a MediaStream via canvas.captureStream() so the
 * existing <video srcObject={stream}> components work unchanged.
 *
 * It also supports CLIENT -> SERVER frame upload (so video2video pipelines
 * fed from the browser camera or a local video file work over the same
 * WebSocket connection).
 *
 * IMPORTANT: this hook is purely additive. It does NOT touch the
 * WebRTC code path.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface WsStreamNodeInfo {
  index: number;
  node_id: string;
}

export type WsLogLevel = "info" | "warn" | "error";

export interface WsLogEntry {
  ts: number; // epoch ms
  level: WsLogLevel;
  message: string;
}

export interface UseWebSocketStreamOptions {
  /** Initial parameters payload (graph, pipeline_ids, prompts...). */
  initialParameters: Record<string, unknown>;
  /** Render FPS used by the canvas captureStream. Server pacing is independent. */
  captureFps?: number;
  /** Auto-connect on mount. Defaults to true. */
  autoConnect?: boolean;
  /** Optional override for the WebSocket URL path. Defaults to /api/v1/ws/stream. */
  path?: string;
  /** Notification handler for backend JSON messages (parameter updates etc.). */
  onNotification?: (msg: Record<string, unknown>) => void;
  /** Called when the stream stops on either side. */
  onStreamStop?: () => void;
  /** Maximum number of log entries to keep in memory. Defaults to 500. */
  logBufferSize?: number;
}

export interface UseWebSocketStreamResult {
  /** Map of sink_node_id -> MediaStream (use as <video srcObject>). */
  streams: Record<string, MediaStream>;
  /** Convenience: first sink's MediaStream. */
  primaryStream: MediaStream | null;
  /** Sink list reported by the server. */
  sinks: WsStreamNodeInfo[];
  /** Source list reported by the server (graph source nodes you must feed). */
  sources: WsStreamNodeInfo[];
  /** True when the server reports it expects video uploads from the client. */
  expectsInputVideo: boolean;
  isConnecting: boolean;
  isConnected: boolean;
  error: string | null;
  /** Backend session id assigned to this WS stream (mirrors WebRTC sessionId). */
  sessionId: string | null;
  /** FPS measured per sink_node_id. */
  fps: Record<string, number>;
  /**
   * Receive bandwidth in bits/sec, sampled per sink_node_id over the last
   * second. Mirrors the WebRTC `bytesReceived`-derived bitrate so the
   * stats UI can display the same number regardless of transport.
   */
  bitrate: Record<string, number>;
  /**
   * End-to-end latency (ms), measured per sink_node_id.
   *
   * Each uploaded frame is stamped with a 16-bit sequence number; the server
   * threads it through the pipeline as the frame PTS and echoes the same
   * value back on the corresponding output JPEG. The hook records the
   * upload timestamp for each seq and, when the matching output frame
   * arrives, reports `now - upload_ts` as the EWMA-smoothed latency.
   *
   * Returns 0 (no entry) if no matched frame has been observed yet, or if
   * the pipeline path drops timestamps (e.g. cloud relay mode).
   */
  latencyMs: Record<string, number>;
  connect: () => void;
  disconnect: () => void;
  /** Send a parameter-update JSON message (mirrors the WebRTC data channel). */
  sendParameterUpdate: (params: Record<string, unknown>) => void;
  /** Upload a single video frame (as JPEG bytes) for source index *idx*. */
  sendVideoFrame: (sourceIdx: number, jpegBytes: Uint8Array) => void;
  /** Visible log buffer + helpers (so UI can show what happened on the wire). */
  logs: WsLogEntry[];
  clearLogs: () => void;
  /** Push an external (e.g. UI-side) log line into the buffer. */
  log: (level: WsLogLevel, message: string) => void;
}

const HEADER_SIZE = 8;
// Server -> client
const MSG_VIDEO_JPEG = 0x01;
// Client -> server
const MSG_INPUT_VIDEO_JPEG = 0x10;

interface SinkRuntime {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  stream: MediaStream;
  frameCount: number;
  lastFpsTs: number;
  /** Bytes received since the last bitrate sample window started. */
  bytesAccum: number;
  lastBitrateTs: number;
}

function buildWsUrl(path: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = window.location.host;
  return `${proto}//${host}${path}`;
}

function readyStateName(rs: number): string {
  switch (rs) {
    case WebSocket.CONNECTING:
      return "CONNECTING";
    case WebSocket.OPEN:
      return "OPEN";
    case WebSocket.CLOSING:
      return "CLOSING";
    case WebSocket.CLOSED:
      return "CLOSED";
    default:
      return `UNKNOWN(${rs})`;
  }
}

export function useWebSocketStream(
  options: UseWebSocketStreamOptions
): UseWebSocketStreamResult {
  const {
    initialParameters,
    captureFps = 15,
    autoConnect = true,
    path = "/api/v1/ws/stream",
    onNotification,
    onStreamStop,
    logBufferSize = 500,
  } = options;

  const [sinks, setSinks] = useState<WsStreamNodeInfo[]>([]);
  const [sources, setSources] = useState<WsStreamNodeInfo[]>([]);
  const [expectsInputVideo, setExpectsInputVideo] = useState(false);
  const [streams, setStreams] = useState<Record<string, MediaStream>>({});
  const [isConnecting, setIsConnecting] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [fps, setFps] = useState<Record<string, number>>({});
  const [bitrate, setBitrate] = useState<Record<string, number>>({});
  const [latencyMs, setLatencyMs] = useState<Record<string, number>>({});
  const [logs, setLogs] = useState<WsLogEntry[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const sinkRuntimesRef = useRef<Record<number, SinkRuntime>>({});
  const sinkInfoByIndexRef = useRef<Record<number, WsStreamNodeInfo>>({});
  const initialParametersRef = useRef(initialParameters);
  initialParametersRef.current = initialParameters;
  const captureFpsRef = useRef(captureFps);
  captureFpsRef.current = captureFps;
  const onNotificationRef = useRef(onNotification);
  onNotificationRef.current = onNotification;
  const onStreamStopRef = useRef(onStreamStop);
  onStreamStopRef.current = onStreamStop;
  const logBufferSizeRef = useRef(logBufferSize);
  logBufferSizeRef.current = logBufferSize;

  // ---- End-to-end latency tracking --------------------------------------
  // Each upload is tagged with a monotonically-increasing 16-bit seq; the
  // server echoes it back as `flags` on the corresponding output JPEG. We
  // remember the upload timestamp keyed by seq so we can compute
  // capture-to-display latency exactly when the matching frame returns.
  //
  // Special case: seq 0 is reserved for "unknown / no match available", so
  // the counter starts at 1 and skips 0 on wrap-around.
  const nextSeqRef = useRef<number>(1);
  // Map<seq, performance.now() ms at upload>. Bounded LRU-style: oldest
  // entries are dropped once we exceed the cap (covers the case where the
  // pipeline drops some frames so their seqs never come back).
  const uploadTimestampsRef = useRef<Map<number, number>>(new Map());
  const LATENCY_MAP_MAX = 256;
  // EWMA smoothing factor for the displayed latency (per sink). 0.2 trades
  // ~5-frame averaging against responsiveness to sudden changes.
  const LATENCY_EWMA_ALPHA = 0.2;
  const latencyEwmaRef = useRef<Record<string, number>>({});

  const log = useCallback((level: WsLogLevel, message: string) => {
    const entry: WsLogEntry = { ts: Date.now(), level, message };
    // Mirror to console for power users.
    if (level === "error") console.error("[WsStream]", message);
    else if (level === "warn") console.warn("[WsStream]", message);
    else console.log("[WsStream]", message);
    setLogs(prev => {
      const max = logBufferSizeRef.current;
      const next = prev.length >= max ? prev.slice(prev.length - max + 1) : prev.slice();
      next.push(entry);
      return next;
    });
  }, []);

  const clearLogs = useCallback(() => setLogs([]), []);

  const cleanup = useCallback(() => {
    for (const rt of Object.values(sinkRuntimesRef.current)) {
      rt.stream.getTracks().forEach(t => t.stop());
    }
    sinkRuntimesRef.current = {};
    sinkInfoByIndexRef.current = {};
    uploadTimestampsRef.current.clear();
    latencyEwmaRef.current = {};
    nextSeqRef.current = 1;
    setSinks([]);
    setSources([]);
    setExpectsInputVideo(false);
    setStreams({});
    setFps({});
    setBitrate({});
    setLatencyMs({});
    setSessionId(null);
  }, []);

  const disconnect = useCallback(() => {
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws) {
      log("info", `disconnect() called; readyState=${readyStateName(ws.readyState)}`);
      try {
        ws.close();
      } catch {
        // ignore
      }
    }
    cleanup();
    setIsConnected(false);
    setIsConnecting(false);
  }, [cleanup, log]);

  const ensureSinkRuntime = useCallback(
    (sinkIdx: number): SinkRuntime | null => {
      const existing = sinkRuntimesRef.current[sinkIdx];
      if (existing) return existing;

      const info = sinkInfoByIndexRef.current[sinkIdx];
      if (!info) return null;

      const canvas = document.createElement("canvas");
      canvas.width = 512;
      canvas.height = 512;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        log("error", "Failed to get 2D canvas context");
        return null;
      }
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const stream: MediaStream = (canvas as any).captureStream(
        captureFpsRef.current
      );
      const rt: SinkRuntime = {
        canvas,
        ctx,
        stream,
        frameCount: 0,
        lastFpsTs: performance.now(),
        bytesAccum: 0,
        lastBitrateTs: performance.now(),
      };
      sinkRuntimesRef.current[sinkIdx] = rt;
      setStreams(prev => ({ ...prev, [info.node_id]: stream }));
      log("info", `Created MediaStream for sink "${info.node_id}" (idx=${sinkIdx})`);
      return rt;
    },
    [log]
  );

  const recordLatencyForSeq = useCallback((sinkIdx: number, seq: number) => {
    // seq == 0 means "no match available" — server didn't carry a PTS
    // through the pipeline (cloud relay mode, or first few frames before
    // the first uploaded one made it through). Skip silently.
    if (!seq) return;
    const map = uploadTimestampsRef.current;
    const sentAt = map.get(seq);
    if (sentAt === undefined) return;
    map.delete(seq);
    const elapsed = performance.now() - sentAt;
    if (!Number.isFinite(elapsed) || elapsed < 0) return;

    const info = sinkInfoByIndexRef.current[sinkIdx];
    if (!info) return;
    const key = info.node_id;
    const prev = latencyEwmaRef.current[key];
    const ewma =
      prev === undefined
        ? elapsed
        : prev * (1 - LATENCY_EWMA_ALPHA) + elapsed * LATENCY_EWMA_ALPHA;
    latencyEwmaRef.current[key] = ewma;
    setLatencyMs(prevMap => ({ ...prevMap, [key]: ewma }));
  }, []);

  const handleVideoJpeg = useCallback(
    (sinkIdx: number, payload: Uint8Array, seq: number) => {
      const rt = ensureSinkRuntime(sinkIdx);
      if (!rt) return;

      // Record latency immediately on receive — using onload would also
      // include browser JPEG-decode time, which is part of the user-
      // perceived latency but is best reported separately. We pick
      // "wire-arrival" semantics here so the metric matches what the
      // server thinks it sent.
      recordLatencyForSeq(sinkIdx, seq);

      // Accumulate received bytes (header + JPEG payload combined into
      // payload.byteLength here; close enough — header is 8B per frame
      // which is ~0.1% noise at typical JPEG sizes). Sample once per
      // second so the WS bitrate readout matches what WebRTC stats
      // report (bits/sec averaged over a 1s window).
      rt.bytesAccum += payload.byteLength;
      const nowBr = performance.now();
      const dtBr = nowBr - rt.lastBitrateTs;
      if (dtBr >= 1000) {
        const info = sinkInfoByIndexRef.current[sinkIdx];
        if (info) {
          const bps = (rt.bytesAccum * 8 * 1000) / dtBr;
          setBitrate(prev => ({ ...prev, [info.node_id]: bps }));
        }
        rt.bytesAccum = 0;
        rt.lastBitrateTs = nowBr;
      }

      const blob = new Blob([payload], { type: "image/jpeg" });
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        try {
          if (
            rt.canvas.width !== img.width ||
            rt.canvas.height !== img.height
          ) {
            rt.canvas.width = img.width;
            rt.canvas.height = img.height;
          }
          rt.ctx.drawImage(img, 0, 0, img.width, img.height);

          rt.frameCount += 1;
          const now = performance.now();
          const dt = now - rt.lastFpsTs;
          if (dt >= 1000) {
            const info = sinkInfoByIndexRef.current[sinkIdx];
            if (info) {
              const measured = (rt.frameCount * 1000) / dt;
              setFps(prev => ({ ...prev, [info.node_id]: measured }));
            }
            rt.frameCount = 0;
            rt.lastFpsTs = now;
          }
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        log("warn", "Failed to decode incoming JPEG frame");
      };
      img.src = url;
    },
    [ensureSinkRuntime, log, recordLatencyForSeq]
  );

  const handleBinary = useCallback(
    (buffer: ArrayBuffer) => {
      if (buffer.byteLength < HEADER_SIZE) return;
      const view = new DataView(buffer);
      const msgType = view.getUint8(0);
      const sinkIdx = view.getUint8(1);
      // 16-bit "flags" — repurposed as the upstream seq the server is
      // echoing back to us so we can compute end-to-end latency.
      const seq = view.getUint16(2);
      const payloadLen = view.getUint32(4);
      if (HEADER_SIZE + payloadLen > buffer.byteLength) {
        log("warn", "truncated binary frame from server");
        return;
      }
      const payload = new Uint8Array(buffer, HEADER_SIZE, payloadLen);
      if (msgType === MSG_VIDEO_JPEG) {
        handleVideoJpeg(sinkIdx, payload, seq);
      } else {
        log("warn", `unknown msg type 0x${msgType.toString(16)}`);
      }
    },
    [handleVideoJpeg, log]
  );

  const handleText = useCallback(
    (raw: string) => {
      let payload: Record<string, unknown>;
      try {
        payload = JSON.parse(raw);
      } catch {
        log("warn", `non-JSON text frame: ${raw.slice(0, 200)}`);
        return;
      }
      const ptype = payload.type;
      if (ptype === "stream_started") {
        const sinksInfo = (payload.sinks as WsStreamNodeInfo[]) || [];
        const sourcesInfo = (payload.sources as WsStreamNodeInfo[]) || [];
        sinkInfoByIndexRef.current = {};
        for (const s of sinksInfo) {
          sinkInfoByIndexRef.current[s.index] = s;
        }
        setSinks(sinksInfo);
        setSources(sourcesInfo);
        setExpectsInputVideo(Boolean(payload.expects_input_video));
        const sid = typeof payload.session_id === "string" ? payload.session_id : null;
        setSessionId(sid);
        setIsConnected(true);
        setIsConnecting(false);
        log(
          "info",
          `stream_started session=${payload.session_id} sinks=${sinksInfo
            .map(s => s.node_id)
            .join(",") || "(none)"} sources=${
            sourcesInfo.map(s => s.node_id).join(",") || "(none)"
          } expects_input=${payload.expects_input_video}`
        );
      } else if (ptype === "error") {
        const msg = String(payload.message ?? "stream error");
        setError(msg);
        log("error", `backend error: ${msg}`);
      } else if (ptype === "stream_stopped") {
        log("info", "backend reported stream_stopped");
        onStreamStopRef.current?.();
      } else {
        if (typeof ptype === "string") {
          log("info", `notification type=${ptype}`);
        }
        onNotificationRef.current?.(payload);
      }
    },
    [log]
  );

  const connect = useCallback(() => {
    if (wsRef.current) {
      log("warn", `connect() ignored, already have a socket (state=${readyStateName(wsRef.current.readyState)})`);
      return;
    }
    setError(null);
    setIsConnecting(true);

    const url = buildWsUrl(path);
    log("info", `connecting to ${url}`);
    let ws: WebSocket;
    try {
      ws = new WebSocket(url);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      log("error", `WebSocket constructor threw: ${msg}`);
      setError(`WebSocket constructor failed: ${msg}`);
      setIsConnecting(false);
      return;
    }
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      log(
        "info",
        `WebSocket OPEN (extensions=${ws.extensions || "-"}, protocol=${ws.protocol || "-"})`
      );
      try {
        const initStr = JSON.stringify(initialParametersRef.current);
        log("info", `sending init payload (${initStr.length} bytes)`);
        ws.send(initStr);
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        log("error", `failed to send init: ${msg}`);
      }
    };
    ws.onmessage = ev => {
      if (typeof ev.data === "string") {
        handleText(ev.data);
      } else if (ev.data instanceof ArrayBuffer) {
        handleBinary(ev.data);
      } else if (ev.data instanceof Blob) {
        ev.data
          .arrayBuffer()
          .then(handleBinary)
          .catch(e =>
            log(
              "warn",
              `Blob.arrayBuffer() failed: ${e instanceof Error ? e.message : String(e)}`
            )
          );
      }
    };
    ws.onerror = ev => {
      // The browser hides the underlying reason from JS for security; log
      // whatever we do know and let onclose carry the close code.
      log("error", `WebSocket onerror fired (event=${(ev as Event).type || "error"})`);
      setError("WebSocket error (handshake or transport failed)");
    };
    ws.onclose = ev => {
      log(
        ev.wasClean ? "info" : "warn",
        `WebSocket CLOSED code=${ev.code} reason=${ev.reason || "-"} wasClean=${ev.wasClean}`
      );
      wsRef.current = null;
      setIsConnected(false);
      setIsConnecting(false);
      cleanup();
      if (!ev.wasClean || ev.code !== 1000) {
        setError(prev =>
          prev ?? `WebSocket closed: code=${ev.code}${ev.reason ? ` ${ev.reason}` : ""}`
        );
      }
      onStreamStopRef.current?.();
    };
  }, [path, handleText, handleBinary, cleanup, log]);

  const sendParameterUpdate = useCallback(
    (params: Record<string, unknown>) => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        // Diagnostic: surface drops before the ws is open. If you don't
        // see [WS-FE] send below but expect a prompt to take effect, this
        // is the most likely culprit.
        // eslint-disable-next-line no-console
        console.log(
          "[WS-FE] sendParameterUpdate dropped (ws not open)",
          { readyState: ws?.readyState, keys: Object.keys(params) }
        );
        return;
      }
      try {
        ws.send(JSON.stringify(params));
        // Diagnostic: one line per outbound parameter update so the
        // browser console mirrors the server-side [WS] param_update.
        // We summarize prompts the same way the server does to make
        // visual diffing easy.
        // eslint-disable-next-line no-console
        const prompts = (params as { prompts?: unknown }).prompts;
        let promptSummary: unknown = undefined;
        if (Array.isArray(prompts)) {
          promptSummary = prompts.map((p) => {
            const t =
              typeof p === "string"
                ? p
                : (p as { text?: string; prompt?: string })?.text ??
                  (p as { text?: string; prompt?: string })?.prompt ??
                  "";
            const s = String(t).replace(/\n/g, " ").trim();
            return s.length > 60 ? s.slice(0, 60) + "…" : s;
          });
        }
        // eslint-disable-next-line no-console
        console.log("[WS-FE] send", {
          keys: Object.keys(params),
          prompts: promptSummary,
          node_id: (params as { node_id?: unknown }).node_id,
          _quantized: (params as { _quantized?: unknown })._quantized,
        });
      } catch (e) {
        log(
          "error",
          `sendParameterUpdate failed: ${e instanceof Error ? e.message : String(e)}`
        );
      }
    },
    [log]
  );

  const sendVideoFrame = useCallback(
    (sourceIdx: number, jpegBytes: Uint8Array) => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      // Allocate the next 16-bit seq, skipping 0 (which the server uses to
      // mean "no match available"). The wraparound is harmless because we
      // only need a tiny LRU window — a few seconds at the configured FPS.
      let seq = nextSeqRef.current;
      let nextSeq = (seq + 1) & 0xffff;
      if (nextSeq === 0) nextSeq = 1;
      nextSeqRef.current = nextSeq;

      // Record the upload timestamp so we can compute end-to-end latency
      // when the matching output frame echoes the same seq back.
      const map = uploadTimestampsRef.current;
      // If we're wrapping around very fast and a stale entry still exists,
      // overwrite it; that frame is gone anyway. Bound the map to avoid
      // unbounded growth when frames are dropped mid-pipeline.
      map.set(seq, performance.now());
      if (map.size > LATENCY_MAP_MAX) {
        // `Map` preserves insertion order, so the first key is the oldest.
        const oldest = map.keys().next().value;
        if (oldest !== undefined) map.delete(oldest);
      }

      // Build binary frame: [msg_type=0x10][index][seq=flags][len][payload]
      const buf = new ArrayBuffer(HEADER_SIZE + jpegBytes.byteLength);
      const view = new DataView(buf);
      view.setUint8(0, MSG_INPUT_VIDEO_JPEG);
      view.setUint8(1, sourceIdx & 0xff);
      view.setUint16(2, seq);
      view.setUint32(4, jpegBytes.byteLength);
      new Uint8Array(buf, HEADER_SIZE).set(jpegBytes);
      try {
        ws.send(buf);
        // TEMP DEBUG: trace upload seq. Remove once verified.
        if (seq % 30 === 1) {
          // eslint-disable-next-line no-console
          console.log("[lat] tx seq=", seq, "mapSize=", map.size);
        }
      } catch (e) {
        // Roll back the timestamp record so a transient send failure
        // doesn't leave a stale entry blocking the LRU window forever.
        map.delete(seq);
        log(
          "warn",
          `sendVideoFrame failed: ${e instanceof Error ? e.message : String(e)}`
        );
      }
    },
    [log]
  );

  useEffect(() => {
    if (autoConnect) {
      connect();
    }
    return () => {
      disconnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const primaryStream = useMemo(() => {
    const first = sinks[0];
    return first ? streams[first.node_id] || null : null;
  }, [sinks, streams]);

  return {
    streams,
    primaryStream,
    sinks,
    sources,
    expectsInputVideo,
    isConnecting,
    isConnected,
    error,
    sessionId,
    fps,
    bitrate,
    latencyMs,
    connect,
    disconnect,
    sendParameterUpdate,
    sendVideoFrame,
    logs,
    clearLogs,
    log,
  };
}
