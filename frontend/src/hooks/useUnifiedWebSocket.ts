/**
 * WebSocket-transport hook with the same surface as `useUnifiedWebRTC`.
 *
 * This is the "WS-mode" sibling of `useUnifiedWebRTC`: it wraps
 * `useWebSocketStream` so the rest of `StreamPage` can swap transports
 * without caring about the protocol underneath.
 *
 * What stays the same as the WebRTC hook:
 *   - `startStream(initialParameters, stream, sinkNodeIds, sourceNodeStreams)`
 *   - `stopStream`, `updateVideoTrack`, `updateSourceNodeTrack`
 *   - `remoteStream` / `remoteStreams` shaped identically (canvas captureStream)
 *   - `streamError` / `clearStreamError` semantics
 *   - `sessionId`, `peerConnectionRef`, `sinkNodeIdsRef`, `sinkMidMapRef`
 *
 * What's intentionally different (and stubbed):
 *   - `peerConnectionRef.current` is always `null`. Code that branches on
 *     "this is WS" should detect that. `useWebRTCStats` already does so.
 *   - `sinkMidMapRef` always `{}` because WS has no transceiver MIDs;
 *     `useWebRTCStats` falls back to a single-sink mapping in that case.
 *   - Audio is not (yet) carried by the WS protocol — see the project plan.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import {
  useWebSocketStream,
  type WsStreamNodeInfo,
} from "./useWebSocketStream";
import type { PromptItem, PromptTransition, GraphConfig } from "../lib/api";

interface InitialParameters {
  input_mode?: "text" | "video";
  prompts?: string[] | PromptItem[];
  prompt_interpolation_method?: "linear" | "slerp";
  transition?: PromptTransition;
  denoising_step_list?: number[];
  noise_scale?: number;
  noise_controller?: boolean;
  manage_cache?: boolean;
  kv_cache_attention_bias?: number;
  vace_ref_images?: string[];
  vace_context_scale?: number;
  pipeline_ids?: string[];
  images?: string[];
  first_frame_image?: string;
  last_frame_image?: string;
  input_source?: {
    enabled: boolean;
    source_type: string;
    source_name: string;
    flip_vertical?: boolean;
  };
  produces_video?: boolean;
  produces_audio?: boolean;
  graph?: GraphConfig;
}

export interface StreamError {
  message: string;
  pipelineId?: string;
  nodeId?: string;
  exceptionType?: string;
  fatal: boolean;
}

interface UseUnifiedWebSocketOptions {
  onStreamStop?: () => void;
  onParametersUpdated?: (parameters: Record<string, unknown>) => void;
  onTempoUpdate?: (data: {
    bpm: number;
    beat_phase: number;
    bar_position: number;
    beat_count: number;
    is_playing: boolean;
  }) => void;
  onChangeScheduled?: (delayMs: number) => void;
  onChangeApplied?: () => void;
}

/** Each source node's upload pipeline runs through one of these. */
interface SourceUploader {
  videoEl: HTMLVideoElement;
  raf: number | null;
}

const UPLOAD_TARGET_FPS = 15;

export function useUnifiedWebSocket(options?: UseUnifiedWebSocketOptions) {
  // Public-shape state — mirrors useUnifiedWebRTC.
  const [remoteStream, setRemoteStream] = useState<MediaStream | null>(null);
  const [remoteStreams, setRemoteStreams] = useState<
    Record<string, MediaStream>
  >({});
  const [connectionState, setConnectionState] =
    useState<RTCPeerConnectionState>("new");
  const [isConnecting, setIsConnecting] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<StreamError | null>(null);
  const streamErrorShownRef = useRef(false);

  // Refs that consumers expect to read.
  const peerConnectionRef = useRef<RTCPeerConnection | null>(null); // always null in WS
  const sinkNodeIdsRef = useRef<string[]>([]);
  const sinkMidMapRef = useRef<Record<string, string>>({}); // always empty in WS

  // The init parameters captured at startStream(). Kept in a ref so we can
  // mutate it (mainly to attach `graph`) without forcing the inner hook to
  // re-render or reconnect.
  const initialParametersRef = useRef<Record<string, unknown>>({});
  const sourceNodeIdsRef = useRef<string[]>([]);
  const uploadersRef = useRef<Record<string, SourceUploader>>({});
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // We toggle `connect` from inside startStream(); since the inner hook is
  // built with autoConnect=false, we drive it manually.
  const wantConnectRef = useRef(false);

  const clearStreamError = useCallback(() => {
    setStreamError(null);
    streamErrorShownRef.current = false;
  }, []);

  // ---- Notification routing (mirrors useUnifiedWebRTC's data channel) ----
  const handleNotification = useCallback(
    (data: Record<string, unknown>) => {
      try {
        if (data.type === "pipeline_error") {
          const message: string =
            typeof data.message === "string" && data.message.length > 0
              ? (data.message as string)
              : "Pipeline error";
          const label = (data.node_id ?? data.pipeline_id) as
            | string
            | undefined;
          setStreamError({
            message,
            pipelineId: data.pipeline_id as string | undefined,
            nodeId: data.node_id as string | undefined,
            exceptionType: data.exception_type as string | undefined,
            fatal: data.fatal !== false,
          });
          if (!streamErrorShownRef.current) {
            streamErrorShownRef.current = true;
            toast.error(label ? `Pipeline Error (${label})` : "Pipeline Error", {
              description: message,
              duration: 8000,
            });
          }
        }

        if (data.type === "stream_stopped") {
          setIsStreaming(false);
          setIsConnecting(false);
          setRemoteStream(null);
          setRemoteStreams({});
          setConnectionState("closed");

          if (data.error_message && !streamErrorShownRef.current) {
            streamErrorShownRef.current = true;
            setStreamError({
              message: data.error_message as string,
              fatal: true,
            });
            toast.error("Pipeline Error", {
              description: data.error_message as string,
              duration: 8000,
            });
          }

          options?.onStreamStop?.();
        }

        if (data.type === "parameters_updated" && data.parameters) {
          options?.onParametersUpdated?.(
            data.parameters as Record<string, unknown>
          );
        }

        if (data.type === "tempo_update") {
          options?.onTempoUpdate?.(
            data as unknown as Parameters<
              NonNullable<UseUnifiedWebSocketOptions["onTempoUpdate"]>
            >[0]
          );
        }
        if (data.type === "change_scheduled") {
          options?.onChangeScheduled?.((data.delay_ms as number) ?? 0);
        }
        if (data.type === "change_applied") {
          options?.onChangeApplied?.();
        }
      } catch (e) {
        console.error("[UnifiedWS] handleNotification error:", e);
      }
    },
    [options]
  );

  const handleStreamStop = useCallback(() => {
    setIsStreaming(false);
    setIsConnecting(false);
    setConnectionState("closed");
    options?.onStreamStop?.();
  }, [options]);

  // The inner WS hook. We build it once with autoConnect=false so the
  // parent can call connect() at the right moment (i.e. when StreamPage
  // calls startStream — same control flow as useUnifiedWebRTC).
  const ws = useWebSocketStream({
    initialParameters: initialParametersRef.current,
    autoConnect: false,
    captureFps: UPLOAD_TARGET_FPS,
    onNotification: handleNotification,
    onStreamStop: handleStreamStop,
  });
  // Keep the inner hook's view of initialParameters in sync — it reads
  // them at WS open time via a ref, so mutating object identity is fine.
  // The hook itself stores these in a ref initialized to the first value.
  // We pass the live ref here so the user's settings are reflected at
  // (re)connect time. No-op when `ws` is already connected.
  // (This is functionally what useWebSocketStream already does internally
  // via `initialParametersRef`, but making it explicit avoids stale init
  // payloads if we ever extract this into something pluggable.)

  // Mirror connection state into RTCPeerConnectionState-shape.
  useEffect(() => {
    if (ws.error && !streamErrorShownRef.current) {
      // Surface transport-level errors in the same shape as WebRTC ones.
      streamErrorShownRef.current = true;
      setStreamError({ message: ws.error, fatal: true });
      toast.error("Stream Error", {
        description: ws.error,
        duration: 8000,
      });
    }
  }, [ws.error]);

  useEffect(() => {
    if (ws.isConnected) {
      setIsConnecting(false);
      setIsStreaming(true);
      setConnectionState("connected");
    } else if (ws.isConnecting) {
      setIsConnecting(true);
      setIsStreaming(false);
      setConnectionState("connecting");
    } else {
      // Disconnected — but only flip flags if we previously asked to be
      // connected. Avoids overwriting "new" on initial mount.
      if (wantConnectRef.current) {
        setIsConnecting(false);
        setIsStreaming(false);
        setConnectionState("disconnected");
      }
    }
  }, [ws.isConnected, ws.isConnecting]);

  // Mirror sinks into the legacy refs/state used by StreamPage. We set the
  // ref synchronously *and* push into remoteStreams when the inner hook's
  // `streams` map changes.
  useEffect(() => {
    sinkNodeIdsRef.current = ws.sinks.map(s => s.node_id);
  }, [ws.sinks]);

  useEffect(() => {
    setRemoteStreams(ws.streams);
    const ids = ws.sinks.map(s => s.node_id);
    if (ids.length > 0 && ws.streams[ids[0]]) {
      setRemoteStream(ws.streams[ids[0]]);
    } else {
      setRemoteStream(null);
    }
  }, [ws.streams, ws.sinks]);

  // ---- Upload pipeline: drive frames from a MediaStream up to the server ---
  // Mirrors WsPreviewPage's startCaptureLoop, but routes per source node id
  // so the multi-source contract from useUnifiedWebRTC is preserved.
  const stopUploaderForSource = useCallback((nodeId: string) => {
    const u = uploadersRef.current[nodeId];
    if (!u) return;
    if (u.raf !== null) cancelAnimationFrame(u.raf);
    try {
      u.videoEl.pause();
      u.videoEl.srcObject = null;
    } catch {
      // ignore
    }
    delete uploadersRef.current[nodeId];
  }, []);

  const stopAllUploaders = useCallback(() => {
    for (const id of Object.keys(uploadersRef.current)) {
      stopUploaderForSource(id);
    }
  }, [stopUploaderForSource]);

  const startUploaderForSource = useCallback(
    (nodeId: string, mediaStream: MediaStream, sourceIdx: number) => {
      // Replace any existing uploader for this node id (track-replace path).
      stopUploaderForSource(nodeId);

      const videoEl = document.createElement("video");
      videoEl.muted = true;
      videoEl.playsInline = true;
      videoEl.autoplay = true;
      videoEl.srcObject = mediaStream;
      const playPromise = videoEl.play();
      if (playPromise) {
        playPromise.catch(e => {
          console.warn(`[UnifiedWS] video.play() failed for ${nodeId}:`, e);
        });
      }

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
      }
      const canvas = captureCanvasRef.current;
      const minPeriodMs = 1000 / UPLOAD_TARGET_FPS;
      let lastSent = 0;

      const tick = () => {
        const u = uploadersRef.current[nodeId];
        if (!u) return;
        u.raf = requestAnimationFrame(tick);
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
          console.warn(`[UnifiedWS] drawImage failed for ${nodeId}:`, e);
          return;
        }
        canvas.toBlob(
          blob => {
            if (!blob) return;
            blob.arrayBuffer().then(buf => {
              ws.sendVideoFrame(sourceIdx, new Uint8Array(buf));
            });
          },
          "image/jpeg",
          0.7
        );
      };

      const u: SourceUploader = { videoEl, raf: null };
      uploadersRef.current[nodeId] = u;
      u.raf = requestAnimationFrame(tick);
    },
    [stopUploaderForSource, ws]
  );

  // When the server reports its source list, attach uploaders for any
  // streams the caller already provided via startStream().
  useEffect(() => {
    if (!ws.isConnected) return;
    if (ws.sources.length === 0) return;
    sourceNodeIdsRef.current = ws.sources.map(s => s.node_id);

    // Bootstrap: nothing to do here — startStream() schedules attach via
    // pendingSourceStreamsRef below as soon as `sources` is populated.
  }, [ws.isConnected, ws.sources]);

  // Streams queued by startStream() before the WS handshake completes are
  // held here, then attached once the server reports its source list.
  const pendingSourceStreamsRef = useRef<Record<string, MediaStream>>({});

  useEffect(() => {
    if (!ws.isConnected) return;
    if (ws.sources.length === 0) return;
    const sourcesByNodeId: Record<string, number> = {};
    ws.sources.forEach(s => {
      sourcesByNodeId[s.node_id] = s.index;
    });
    for (const [nodeId, stream] of Object.entries(
      pendingSourceStreamsRef.current
    )) {
      const idx = sourcesByNodeId[nodeId];
      if (idx === undefined) {
        // Server doesn't know about this source node — silently drop.
        // This mirrors the WebRTC behavior where a stream that has no
        // matching transceiver is just ignored.
        continue;
      }
      startUploaderForSource(nodeId, stream, idx);
    }
    pendingSourceStreamsRef.current = {};
  }, [ws.isConnected, ws.sources, startUploaderForSource]);

  // ---- Public API mirroring useUnifiedWebRTC ----
  const startStream = useCallback(
    async (
      initialParameters?: InitialParameters,
      stream?: MediaStream,
      sinkNodeIds?: string[],
      sourceNodeStreams?: Record<string, MediaStream>
    ) => {
      if (isConnecting || ws.isConnected) return;

      setStreamError(null);
      streamErrorShownRef.current = false;
      setIsConnecting(true);
      setConnectionState("connecting");

      // Replace the contents of initialParametersRef in-place — the inner
      // hook closed over the original object.
      const target = initialParametersRef.current as Record<string, unknown>;
      for (const k of Object.keys(target)) delete target[k];
      Object.assign(target, initialParameters ?? {});

      // Cache sink node ids upfront so consumers reading sinkNodeIdsRef
      // before the server's stream_started lands still get the expected
      // set. The later effect from ws.sinks will overwrite this with the
      // server-authoritative list (which should match).
      if (sinkNodeIds) sinkNodeIdsRef.current = sinkNodeIds;

      // Build the queued source-stream map. Multi-source path takes
      // precedence; otherwise treat the single-stream path as
      // "primary source" — the source node id is unknown until the server
      // replies, so we attach by index later.
      pendingSourceStreamsRef.current = {};
      if (sourceNodeStreams) {
        Object.assign(pendingSourceStreamsRef.current, sourceNodeStreams);
      } else if (stream) {
        // Single-source: we'll route to whatever node id the server
        // reports as source idx 0. Stash under a placeholder key so the
        // post-connect effect can find it.
        pendingSourceStreamsRef.current = { __PRIMARY__: stream };
      }

      wantConnectRef.current = true;
      ws.connect();
    },
    [isConnecting, ws]
  );

  // Special-case wiring for the "primary single-source" path: when
  // ws.sources is reported and we have a __PRIMARY__ stream, attach it to
  // sources[0].
  useEffect(() => {
    if (!ws.isConnected) return;
    if (ws.sources.length === 0) return;
    const primary = pendingSourceStreamsRef.current.__PRIMARY__;
    if (!primary) return;
    const first = ws.sources[0];
    startUploaderForSource(first.node_id, primary, first.index);
    delete pendingSourceStreamsRef.current.__PRIMARY__;
  }, [ws.isConnected, ws.sources, startUploaderForSource]);

  const stopStream = useCallback(() => {
    wantConnectRef.current = false;
    stopAllUploaders();
    pendingSourceStreamsRef.current = {};
    ws.disconnect();
    setIsStreaming(false);
    setIsConnecting(false);
    setConnectionState("closed");
    setRemoteStream(null);
    setRemoteStreams({});
  }, [stopAllUploaders, ws]);

  const updateVideoTrack = useCallback(
    async (newStream: MediaStream): Promise<boolean> => {
      if (!ws.isConnected) return false;
      // Mirrors useUnifiedWebRTC.updateVideoTrack: replace the primary
      // (single-source) stream by re-attaching the uploader.
      const first = ws.sources[0];
      if (!first) return false;
      startUploaderForSource(first.node_id, newStream, first.index);
      return true;
    },
    [ws.isConnected, ws.sources, startUploaderForSource]
  );

  const updateSourceNodeTrack = useCallback(
    async (nodeId: string, newStream: MediaStream): Promise<boolean> => {
      if (!ws.isConnected) return false;
      const match = ws.sources.find(s => s.node_id === nodeId);
      if (!match) return false;
      startUploaderForSource(nodeId, newStream, match.index);
      return true;
    },
    [ws.isConnected, ws.sources, startUploaderForSource]
  );

  // IMPORTANT: depend on the *individual* stable callback, NOT on the whole
  // `ws` object. `useWebSocketStream` returns a fresh object literal every
  // render (see its return statement), so `[ws]` would invalidate this
  // useCallback every render and any consumer effect that depends on
  // `sendParameterUpdate` (e.g. the `quantize_mode` / `beat_cache_reset_rate`
  // / `input_source` effects in `StreamPage`) would re-fire ~1Hz when
  // fps/bitrate tickers update internal state, flooding the backend with
  // duplicate parameter updates and starving prompt updates. The inner
  // `ws.sendParameterUpdate` is itself wrapped in `useCallback([log])` with
  // a stable `log` reference, so this derived callback is now stable too.
  const wsSendParameterUpdate = ws.sendParameterUpdate;
  const sendParameterUpdate = useCallback(
    (params: Record<string, unknown>) => {
      // Filter undefined/null so the WS contract matches the data-channel
      // one byte-for-byte.
      const filtered: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(params)) {
        if (v !== undefined && v !== null) filtered[k] = v;
      }
      if (Object.keys(filtered).length === 0) return;
      wsSendParameterUpdate(filtered);
    },
    [wsSendParameterUpdate]
  );

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      stopAllUploaders();
    };
  }, [stopAllUploaders]);

  // The exposed shape is byte-compatible with useUnifiedWebRTC's return.
  return useMemo(
    () => ({
      remoteStream,
      remoteStreams,
      connectionState,
      isConnecting,
      isStreaming,
      streamError,
      clearStreamError,
      peerConnectionRef,
      sinkNodeIdsRef,
      sinkMidMapRef,
      sessionId: ws.sessionId,
      startStream,
      stopStream,
      updateVideoTrack,
      updateSourceNodeTrack,
      sendParameterUpdate,
      // ---- WS-only extensions for stats forwarding ----
      wsFps: ws.fps,
      wsBitrate: ws.bitrate,
      wsLatencyMs: ws.latencyMs,
      wsSinks: ws.sinks as WsStreamNodeInfo[],
    }),
    [
      remoteStream,
      remoteStreams,
      connectionState,
      isConnecting,
      isStreaming,
      streamError,
      clearStreamError,
      ws.sessionId,
      ws.fps,
      ws.bitrate,
      ws.latencyMs,
      ws.sinks,
      startStream,
      stopStream,
      updateVideoTrack,
      updateSourceNodeTrack,
      sendParameterUpdate,
    ]
  );
}
