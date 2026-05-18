/**
 * Standalone WebSocket-streaming preview page.
 *
 * Open with `?ws=1` (or `?transport=ws`) to bypass the WebRTC stack entirely
 * and stream video over a single WebSocket connection. Useful when ICE/STUN
 * fails (typical for restricted networks where UDP is blocked).
 *
 * Feature parity with the WebRTC page (where applicable):
 *  - Video2Video: pick a video file *or* the webcam as the source. Frames
 *    are JPEG-encoded in-browser and uploaded over the same WebSocket.
 *  - Live log panel: every connection event (open/error/close, init send,
 *    backend messages, source frame upload progress, ...) is captured and
 *    rendered so users can copy/paste the log instead of digging into the
 *    browser DevTools.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useWebSocketStream, type WsLogEntry } from "../hooks/useWebSocketStream";

interface WsPreviewPageProps {
  /** Pipeline ID to load. Defaults to "longlive" (matches the user's setup). */
  defaultPipelineId?: string;
}

type SourceKind = "sample" | "file" | "camera";

const SOURCE_NODE_ID = "input";
const PIPELINE_NODE_ID = "longlive_node";
const SINK_NODE_ID = "output";

// Mirrors `SAMPLE_VIDEOS` in `hooks/useVideoSource.ts` so the WS preview
// shows the same default video set as the regular WebRTC page.
const SAMPLE_VIDEOS = [
  "/assets/test.mp4",
  "/assets/test1.mp4",
  "/assets/test2.mp4",
];

function formatTime(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(
    d.getMilliseconds(),
    3
  )}`;
}

function formatLogs(entries: WsLogEntry[]): string {
  return entries
    .map(e => `[${formatTime(e.ts)}] [${e.level.toUpperCase()}] ${e.message}`)
    .join("\n");
}

export function WsPreviewPage({
  defaultPipelineId = "longlive",
}: WsPreviewPageProps) {
  const [pipelineId, setPipelineId] = useState(defaultPipelineId);
  // Prompt has two flavors:
  //   - `draftPrompt`: what's in the textarea right now (user is typing).
  //   - `appliedPrompt`: what was last actually pushed into the pipeline.
  // We decouple them so editing the textarea doesn't reshuffle pipeline
  // params on every keystroke; the user explicitly clicks "Apply prompt"
  // to push the change. This also keeps `initialParameters` (used by the
  // hook to send the WS init message on (re)connect) stable until the
  // user has confirmed the change.
  const DEFAULT_PROMPT =
    "A 3D animated scene. A panda walks along a path towards the camera in a park on a spring day.";
  const [draftPrompt, setDraftPrompt] = useState(DEFAULT_PROMPT);
  const [appliedPrompt, setAppliedPrompt] = useState(DEFAULT_PROMPT);
  const [sourceKind, setSourceKind] = useState<SourceKind>("sample");
  const [sampleIndex, setSampleIndex] = useState(0);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [started, setStarted] = useState(false);
  const [pipelineLoadStatus, setPipelineLoadStatus] = useState<string>("idle");
  const [uploadFps, setUploadFps] = useState<number>(0);

  // Build the same shape of `initialParameters` that `/api/v1/webrtc/offer`
  // expects. Graph: source -> pipeline -> sink (true video2video).
  const initialParameters = useMemo(
    () => ({
      input_mode: "video",
      prompts: [{ text: appliedPrompt, weight: 100.0 }],
      prompt_interpolation_method: "linear",
      noise_scale: 0.7,
      noise_controller: true,
      denoising_step_list: [1000, 750, 500, 250],
      manage_cache: true,
      pipeline_ids: [pipelineId],
      produces_video: true,
      produces_audio: false,
      fps: 15,
      jpeg_quality: 75,
      graph: {
        nodes: [
          {
            id: SOURCE_NODE_ID,
            type: "source",
            source_mode: "video",
            source_flip_vertical: false,
            tempo_sync: false,
          },
          {
            id: PIPELINE_NODE_ID,
            type: "pipeline",
            pipeline_id: pipelineId,
            source_flip_vertical: false,
            tempo_sync: false,
          },
          {
            id: SINK_NODE_ID,
            type: "sink",
            source_flip_vertical: false,
            tempo_sync: false,
          },
        ],
        edges: [
          {
            from_node: SOURCE_NODE_ID,
            from_port: "video",
            to_node: PIPELINE_NODE_ID,
            to_port: "video",
            kind: "stream",
          },
          {
            from_node: PIPELINE_NODE_ID,
            from_port: "video",
            to_node: SINK_NODE_ID,
            to_port: "video",
            kind: "stream",
          },
        ],
      },
    }),
    [pipelineId, appliedPrompt]
  );

  const {
    primaryStream,
    sinks,
    sources,
    expectsInputVideo,
    isConnecting,
    isConnected,
    error,
    fps,
    latencyMs,
    connect,
    disconnect,
    sendParameterUpdate,
    sendVideoFrame,
    logs,
    clearLogs,
    log,
  } = useWebSocketStream({
    initialParameters,
    captureFps: 15,
    autoConnect: false,
  });

  const outputVideoRef = useRef<HTMLVideoElement>(null);
  const localVideoRef = useRef<HTMLVideoElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureLoopRef = useRef<number | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const fileObjectUrlRef = useRef<string | null>(null);
  const uploadFrameCountRef = useRef(0);
  const uploadFpsTickRef = useRef(performance.now());

  // Bind output (server -> client) MediaStream to <video>.
  useEffect(() => {
    if (outputVideoRef.current && primaryStream) {
      outputVideoRef.current.srcObject = primaryStream;
    }
  }, [primaryStream]);

  // ---- Capture loop: pull frames from <video> -> canvas -> JPEG -> WS ----
  const stopCaptureLoop = useCallback(() => {
    if (captureLoopRef.current !== null) {
      cancelAnimationFrame(captureLoopRef.current);
      captureLoopRef.current = null;
      log("info", "capture loop stopped");
    }
  }, [log]);

  const startCaptureLoop = useCallback(
    (videoEl: HTMLVideoElement, sourceIdx: number) => {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const canvas = captureCanvasRef.current;
      const targetFps = 15;
      const minPeriodMs = 1000 / targetFps;
      let lastSent = 0;
      log("info", `capture loop started (target=${targetFps} fps -> source idx ${sourceIdx})`);

      const tick = () => {
        captureLoopRef.current = requestAnimationFrame(tick);
        const now = performance.now();
        if (now - lastSent < minPeriodMs) return;
        if (videoEl.readyState < 2 || videoEl.videoWidth === 0) return;
        lastSent = now;

        if (canvas.width !== videoEl.videoWidth) {
          canvas.width = videoEl.videoWidth;
        }
        if (canvas.height !== videoEl.videoHeight) {
          canvas.height = videoEl.videoHeight;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        try {
          ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
        } catch (e) {
          log(
            "warn",
            `drawImage failed: ${e instanceof Error ? e.message : String(e)}`
          );
          return;
        }
        canvas.toBlob(
          blob => {
            if (!blob) {
              log("warn", "canvas.toBlob returned null");
              return;
            }
            blob.arrayBuffer().then(buf => {
              sendVideoFrame(sourceIdx, new Uint8Array(buf));
              uploadFrameCountRef.current += 1;
              const t = performance.now();
              const dt = t - uploadFpsTickRef.current;
              if (dt >= 1000) {
                const measured = (uploadFrameCountRef.current * 1000) / dt;
                setUploadFps(measured);
                uploadFrameCountRef.current = 0;
                uploadFpsTickRef.current = t;
              }
            });
          },
          "image/jpeg",
          0.7
        );
      };
      captureLoopRef.current = requestAnimationFrame(tick);
    },
    [log, sendVideoFrame]
  );

  // Once connected & the server reports a source, wire up the local video
  // capture pipeline so frames start flowing upstream.
  useEffect(() => {
    if (!isConnected) return;
    if (!expectsInputVideo) {
      log("info", "server does not expect input video; skipping capture loop");
      return;
    }
    if (sources.length === 0) {
      log("warn", "expects_input_video=true but no sources reported");
      return;
    }
    const videoEl = localVideoRef.current;
    if (!videoEl) {
      log("warn", "local <video> not yet mounted");
      return;
    }
    const sourceIdx = sources[0].index;
    // Make sure the <video> is actually playing before we try to capture.
    const onPlaying = () => {
      log(
        "info",
        `local video playing: ${videoEl.videoWidth}x${videoEl.videoHeight}`
      );
      startCaptureLoop(videoEl, sourceIdx);
    };
    if (!videoEl.paused && videoEl.readyState >= 2) {
      onPlaying();
    } else {
      videoEl.addEventListener("playing", onPlaying, { once: true });
    }
    return () => {
      videoEl.removeEventListener("playing", onPlaying);
      stopCaptureLoop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isConnected, expectsInputVideo, sources]);

  // ---- Source acquisition ----
  const acquireCamera = useCallback(async (): Promise<MediaStream | null> => {
    log("info", "requesting camera (getUserMedia)…");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 512 }, height: { ideal: 512 } },
        audio: false,
      });
      cameraStreamRef.current = stream;
      log(
        "info",
        `camera acquired: ${stream
          .getVideoTracks()
          .map(t => t.label || "video")
          .join(", ")}`
      );
      return stream;
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      log("error", `getUserMedia failed: ${msg}`);
      return null;
    }
  }, [log]);

  const setupLocalVideo = useCallback(async (): Promise<boolean> => {
    const videoEl = localVideoRef.current;
    if (!videoEl) {
      log("error", "local <video> ref is null at setup time");
      return false;
    }
    if (sourceKind === "camera") {
      const stream = await acquireCamera();
      if (!stream) return false;
      videoEl.srcObject = stream;
      videoEl.muted = true;
      try {
        await videoEl.play();
      } catch (e) {
        log(
          "warn",
          `videoEl.play() rejected: ${e instanceof Error ? e.message : String(e)}`
        );
      }
      return true;
    }
    if (sourceKind === "sample") {
      const url = SAMPLE_VIDEOS[sampleIndex % SAMPLE_VIDEOS.length];
      // Drop any previous object URL.
      if (fileObjectUrlRef.current) {
        URL.revokeObjectURL(fileObjectUrlRef.current);
        fileObjectUrlRef.current = null;
      }
      videoEl.srcObject = null;
      videoEl.src = url;
      videoEl.muted = true;
      videoEl.loop = true;
      videoEl.crossOrigin = "anonymous";
      try {
        await videoEl.play();
        log("info", `sample video playing: ${url}`);
      } catch (e) {
        log(
          "warn",
          `videoEl.play() rejected: ${e instanceof Error ? e.message : String(e)}`
        );
      }
      return true;
    }
    // file
    if (!videoEl.src && !fileObjectUrlRef.current) {
      log("error", "no video file selected");
      return false;
    }
    videoEl.muted = true;
    videoEl.loop = true;
    try {
      await videoEl.play();
      log("info", "local video file is playing");
    } catch (e) {
      log(
        "warn",
        `videoEl.play() rejected: ${e instanceof Error ? e.message : String(e)}`
      );
    }
    return true;
  }, [acquireCamera, log, sampleIndex, sourceKind]);

  const handleFilePicked = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    setVideoFile(f);
    if (fileObjectUrlRef.current) {
      URL.revokeObjectURL(fileObjectUrlRef.current);
      fileObjectUrlRef.current = null;
    }
    const v = localVideoRef.current;
    if (f && v) {
      const url = URL.createObjectURL(f);
      fileObjectUrlRef.current = url;
      v.srcObject = null;
      v.src = url;
      v.muted = true;
      v.loop = true;
      log("info", `file selected: ${f.name} (${f.size} bytes)`);
    }
  };

  // ---- Pipeline load gate ----
  const ensurePipelineLoaded = async (): Promise<boolean> => {
    setPipelineLoadStatus("loading");
    log("info", `POST /api/v1/pipeline/load pipeline_ids=[${pipelineId}]`);
    try {
      const r = await fetch("/api/v1/pipeline/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pipeline_ids: [pipelineId] }),
      });
      if (!r.ok) {
        const text = await r.text();
        setPipelineLoadStatus(`load failed: ${text}`);
        log("error", `pipeline/load failed: HTTP ${r.status} ${text}`);
        return false;
      }
      // Diffusion pipelines (longlive ~10GB, krea, etc.) regularly take
      // 30s–2min to cold-load. Poll every 1s for up to 10 minutes and
      // surface `loading_stage` + `status` on every poll so the user sees
      // real progress instead of a silent wait.
      const POLL_INTERVAL_MS = 1000;
      const MAX_POLLS = 600; // 10 minutes
      let lastReported = "";
      for (let i = 0; i < MAX_POLLS; i++) {
        const s = await fetch("/api/v1/pipeline/status");
        if (s.ok) {
          const data = (await s.json()) as {
            status?: string;
            loading_stage?: string | null;
            error?: string | null;
            pipeline_id?: string | null;
          };
          const reported = `${data.status ?? "?"}${
            data.loading_stage ? ` (${data.loading_stage})` : ""
          }`;
          if (reported !== lastReported) {
            log("info", `pipeline/status: ${reported}`);
            setPipelineLoadStatus(reported);
            lastReported = reported;
          }
          if (data.status === "loaded") {
            log("info", `pipeline loaded: ${data.pipeline_id ?? pipelineId}`);
            return true;
          }
          if (data.status === "error") {
            const msg = data.error ?? "unknown error";
            setPipelineLoadStatus(`error: ${msg}`);
            log("error", `pipeline load error: ${msg}`);
            return false;
          }
        } else {
          log("warn", `pipeline/status HTTP ${s.status}`);
        }
        await new Promise(res => setTimeout(res, POLL_INTERVAL_MS));
      }
      setPipelineLoadStatus("load timeout (>10 min)");
      log("error", "pipeline status poll timed out after 10 minutes");
      return false;
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setPipelineLoadStatus(`load error: ${msg}`);
      log("error", `pipeline/load threw: ${msg}`);
      return false;
    }
  };

  // Live-preview the chosen source on the left <video> *before* the user
  // hits Start so they always see what will be streamed (mirrors the WebRTC
  // page, which auto-loads `test.mp4` at idle).
  useEffect(() => {
    if (started) return; // setupLocalVideo owns the element after Start
    const v = localVideoRef.current;
    if (!v) return;
    if (sourceKind === "sample") {
      const url = SAMPLE_VIDEOS[sampleIndex % SAMPLE_VIDEOS.length];
      if (fileObjectUrlRef.current) {
        URL.revokeObjectURL(fileObjectUrlRef.current);
        fileObjectUrlRef.current = null;
      }
      v.srcObject = null;
      v.src = url;
      v.muted = true;
      v.loop = true;
      v.play().catch(() => {
        /* autoplay may need user gesture; ignore */
      });
    } else if (sourceKind === "file") {
      // Keep whatever src was set by handleFilePicked; nothing to do.
      // If the user just switched away from sample, clear the sample url so
      // the preview goes blank and prompts them to pick a file.
      if (v.src && !fileObjectUrlRef.current) {
        v.removeAttribute("src");
        v.load();
      }
    } else if (sourceKind === "camera") {
      // Don't grab the camera until Start (avoid a permission prompt at idle).
      if (v.src && !fileObjectUrlRef.current) {
        v.removeAttribute("src");
        v.load();
      }
      v.srcObject = null;
    }
  }, [sourceKind, sampleIndex, started]);

  const handleCycleSample = () => {
    setSampleIndex(i => (i + 1) % SAMPLE_VIDEOS.length);
  };

  const handleStart = async () => {
    setStarted(true);
    if (sourceKind === "file" && !videoFile) {
      log("error", "Please pick a video file first (or switch to Sample / Webcam)");
      setStarted(false);
      return;
    }
    const ok = await ensurePipelineLoaded();
    if (!ok) {
      setStarted(false);
      return;
    }
    const localOk = await setupLocalVideo();
    if (!localOk) {
      setStarted(false);
      return;
    }
    connect();
  };

  const handleStop = () => {
    stopCaptureLoop();
    disconnect();
    if (cameraStreamRef.current) {
      cameraStreamRef.current.getTracks().forEach(t => t.stop());
      cameraStreamRef.current = null;
    }
    setStarted(false);
  };

  // Push the current draft prompt to the running pipeline without
  // reconnecting. The server's `_handle_text` routes any JSON message into
  // `frame_processor.update_parameters(...)`, which is the same hot-update
  // path used by the WebRTC data channel. We send only the `prompts` field
  // so unrelated params (graph, denoising_step_list, ...) aren't disturbed.
  const handleApplyPrompt = useCallback(() => {
    const next = draftPrompt.trim();
    if (!next) {
      log("warn", "prompt is empty; ignoring apply");
      return;
    }
    const payload = {
      prompts: [{ text: next, weight: 100.0 }],
      prompt_interpolation_method: "linear",
    };
    if (isConnected) {
      sendParameterUpdate(payload);
      log("info", `applied prompt: ${next}`);
    } else {
      // Not connected yet: still update `appliedPrompt` so the next
      // `connect()` call sends the new prompt as part of the WS init
      // message. This is the natural pre-Start flow.
      log(
        "info",
        "not connected; staged prompt will apply on next Start"
      );
    }
    setAppliedPrompt(next);
  }, [draftPrompt, isConnected, log, sendParameterUpdate]);

  // Cleanup file URL on unmount.
  useEffect(() => {
    return () => {
      if (fileObjectUrlRef.current) {
        URL.revokeObjectURL(fileObjectUrlRef.current);
      }
    };
  }, []);

  const status = error
    ? `error: ${error}`
    : isConnected
      ? "streaming"
      : isConnecting
        ? "connecting"
        : "idle";

  const logsText = useMemo(() => formatLogs(logs), [logs]);

  const copyLogs = async () => {
    try {
      await navigator.clipboard.writeText(logsText);
      log("info", "logs copied to clipboard");
    } catch (e) {
      log(
        "warn",
        `clipboard write failed: ${e instanceof Error ? e.message : String(e)}`
      );
    }
  };

  const sinkFps = sinks[0] ? fps[sinks[0].node_id] || 0 : 0;
  const sinkLatency = sinks[0] ? latencyMs[sinks[0].node_id] || 0 : 0;
  const promptDirty = draftPrompt !== appliedPrompt;

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#0b0b0f",
        color: "#e7e7ea",
        padding: "20px",
        fontFamily:
          'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial',
      }}
    >
      <div style={{ maxWidth: 1080, margin: "0 auto" }}>
        <h1 style={{ fontSize: 22, marginBottom: 4 }}>
          WebSocket Stream Preview (video2video)
        </h1>
        <p style={{ color: "#9aa0a6", marginBottom: 16, fontSize: 13 }}>
          TCP fallback for WebRTC. Streams JPEG frames over a single WebSocket
          to bypass ICE/STUN/TURN. Uploads frames from a video file or your
          webcam to drive the pipeline.
        </p>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 12,
            marginBottom: 12,
          }}
        >
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span style={{ fontSize: 12, color: "#9aa0a6" }}>Pipeline ID</span>
            <input
              type="text"
              value={pipelineId}
              onChange={e => setPipelineId(e.target.value)}
              disabled={started}
              style={inputStyle}
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <span style={{ fontSize: 12, color: "#9aa0a6" }}>Status</span>
            <div style={{ ...inputStyle, fontFamily: "ui-monospace, monospace" }}>
              {status} · pipeline: {pipelineLoadStatus} · out fps:{" "}
              {sinkFps.toFixed(1)} · in fps: {uploadFps.toFixed(1)} · e2e:{" "}
              {sinkLatency > 0 ? `${sinkLatency.toFixed(0)} ms` : "—"}
            </div>
          </label>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 4, marginBottom: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
            <span style={{ fontSize: 12, color: "#9aa0a6" }}>
              Prompt
              {promptDirty && (
                <span style={{ marginLeft: 6, color: "#e8b339" }}>
                  · unapplied changes
                </span>
              )}
            </span>
            <button
              onClick={handleApplyPrompt}
              disabled={!promptDirty || !draftPrompt.trim()}
              style={{
                ...smallBtnStyle,
                background: promptDirty ? "#3f6df0" : "#1a1a22",
                color: promptDirty ? "white" : "#cfd2d6",
                borderColor: promptDirty ? "#3f6df0" : "#2a2a31",
                cursor: promptDirty && draftPrompt.trim() ? "pointer" : "not-allowed",
                fontWeight: 600,
              }}
              title={
                isConnected
                  ? "Push the new prompt to the running pipeline"
                  : "Stage the prompt; will apply on next Start"
              }
            >
              {isConnected ? "Apply prompt" : "Stage prompt"}
            </button>
          </div>
          <textarea
            value={draftPrompt}
            onChange={e => setDraftPrompt(e.target.value)}
            onKeyDown={e => {
              // Cmd/Ctrl+Enter is a common shortcut for "submit" in
              // multi-line text inputs; wire it up so users can apply
              // without taking their hands off the keyboard.
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                handleApplyPrompt();
              }
            }}
            rows={2}
            style={{ ...inputStyle, resize: "vertical", fontFamily: "inherit" }}
          />
        </div>

        <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 12, flexWrap: "wrap" }}>
          <span style={{ fontSize: 12, color: "#9aa0a6" }}>Source:</span>
          <label style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input
              type="radio"
              checked={sourceKind === "sample"}
              onChange={() => setSourceKind("sample")}
              disabled={started}
            />
            <span>Sample</span>
          </label>
          <label style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input
              type="radio"
              checked={sourceKind === "file"}
              onChange={() => setSourceKind("file")}
              disabled={started}
            />
            <span>Upload file</span>
          </label>
          <label style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input
              type="radio"
              checked={sourceKind === "camera"}
              onChange={() => setSourceKind("camera")}
              disabled={started}
            />
            <span>Webcam</span>
          </label>
          {sourceKind === "sample" && (
            <>
              <span style={{ fontSize: 12, color: "#cfd2d6", fontFamily: "ui-monospace, monospace" }}>
                {SAMPLE_VIDEOS[sampleIndex % SAMPLE_VIDEOS.length]}
              </span>
              <button
                onClick={handleCycleSample}
                disabled={started}
                style={smallBtnStyle}
                title="Cycle through bundled sample videos"
              >
                Cycle ({((sampleIndex % SAMPLE_VIDEOS.length) + 1)}/{SAMPLE_VIDEOS.length})
              </button>
            </>
          )}
          {sourceKind === "file" && (
            <input
              type="file"
              accept="video/*"
              onChange={handleFilePicked}
              disabled={started}
              style={{ color: "#e7e7ea" }}
            />
          )}
        </div>

        <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
          {!started ? (
            <button onClick={handleStart} style={primaryBtnStyle}>
              Start
            </button>
          ) : (
            <button onClick={handleStop} style={dangerBtnStyle}>
              Stop
            </button>
          )}
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 12,
            marginBottom: 16,
          }}
        >
          <div>
            <div style={panelTitleStyle}>Input (browser → server)</div>
            <div style={panelBoxStyle}>
              <video
                ref={localVideoRef}
                autoPlay
                playsInline
                muted
                loop
                style={videoStyle}
              />
            </div>
          </div>
          <div>
            <div style={panelTitleStyle}>Output (server → browser)</div>
            <div style={panelBoxStyle}>
              <video
                ref={outputVideoRef}
                autoPlay
                playsInline
                muted
                style={videoStyle}
              />
              {!isConnected && (
                <div style={overlayStyle}>
                  {isConnecting
                    ? "Connecting via WebSocket…"
                    : 'Click "Start" to begin streaming'}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Log panel */}
        <div
          style={{
            border: "1px solid #2a2a31",
            borderRadius: 8,
            background: "#0f0f14",
            overflow: "hidden",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              padding: "8px 12px",
              borderBottom: "1px solid #2a2a31",
              alignItems: "center",
            }}
          >
            <span style={{ fontSize: 13, fontWeight: 600 }}>
              Connection log ({logs.length})
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <button onClick={copyLogs} style={smallBtnStyle}>
                Copy
              </button>
              <button onClick={clearLogs} style={smallBtnStyle}>
                Clear
              </button>
            </div>
          </div>
          <pre
            style={{
              margin: 0,
              padding: "10px 12px",
              maxHeight: 280,
              overflow: "auto",
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
              fontSize: 12,
              lineHeight: 1.45,
              color: "#cfd2d6",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            {logsText || "(no entries yet)"}
          </pre>
        </div>
      </div>
    </div>
  );
}

// ----------------------------- styles -----------------------------
const inputStyle: React.CSSProperties = {
  background: "#15151a",
  color: "#e7e7ea",
  border: "1px solid #2a2a31",
  borderRadius: 6,
  padding: "8px 10px",
  fontSize: 13,
};

const primaryBtnStyle: React.CSSProperties = {
  background: "#3f6df0",
  color: "white",
  border: "none",
  borderRadius: 6,
  padding: "8px 14px",
  cursor: "pointer",
  fontWeight: 600,
};

const dangerBtnStyle: React.CSSProperties = {
  ...primaryBtnStyle,
  background: "#d04848",
};

const smallBtnStyle: React.CSSProperties = {
  background: "#1a1a22",
  color: "#cfd2d6",
  border: "1px solid #2a2a31",
  borderRadius: 4,
  padding: "4px 10px",
  fontSize: 12,
  cursor: "pointer",
};

const videoStyle: React.CSSProperties = {
  width: "100%",
  height: "100%",
  objectFit: "contain",
  background: "#000",
};

const overlayStyle: React.CSSProperties = {
  position: "absolute",
  inset: 0,
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  color: "#9aa0a6",
  fontSize: 14,
  pointerEvents: "none",
};

function panelStyle(): React.CSSProperties {
  return {
    position: "relative",
    background: "#000",
    border: "1px solid #2a2a31",
    borderRadius: 8,
    overflow: "hidden",
    aspectRatio: "1 / 1",
  };
}

const panelBoxStyle: React.CSSProperties = panelStyle();

const panelTitleStyle: React.CSSProperties = {
  fontSize: 12,
  color: "#9aa0a6",
  marginBottom: 6,
};

export default WsPreviewPage;
