/**
 * Transport router for the streaming hook used by `StreamPage`.
 *
 * Returns an object with the SAME shape as `useUnifiedWebRTC` regardless
 * of which underlying transport is active. Selection is driven by the URL
 * query string:
 *   - `?ws=1` or `?transport=ws`  -> WebSocket (TCP fallback)
 *   - anything else               -> WebRTC (default)
 *
 * Why both hooks are mounted: React forbids conditional hook calls, so we
 * always invoke both inner hooks and just hand the consumer whichever one
 * is "live". The hook that wasn't selected stays idle (no connection, no
 * uploaders), so there is no real cost.
 *
 * Why this is a separate hook (instead of branching inside `StreamPage`):
 * the `useWebRTCStats` hook needs to know about the active transport so
 * it can fall back to WS-reported FPS/bitrate when the peer connection
 * ref is null. Centralizing the choice here means we have one source of
 * truth (`activeTransport`) instead of a `?ws=1` check sprinkled through
 * the page.
 */

import { useMemo } from "react";
import {
  useUnifiedWebRTC,
} from "./useUnifiedWebRTC";
import { useUnifiedWebSocket } from "./useUnifiedWebSocket";
import type { WsStreamNodeInfo } from "./useWebSocketStream";

export type StreamTransport = "webrtc" | "websocket";

export function detectActiveTransport(): StreamTransport {
  if (typeof window === "undefined") return "webrtc";
  const params = new URLSearchParams(window.location.search);
  if (params.get("ws") === "1") return "websocket";
  if (params.get("transport") === "ws") return "websocket";
  return "webrtc";
}

interface UseStreamTransportOptions {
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

export interface StreamTransportResult {
  transport: StreamTransport;

  // ---- Common surface (subset that StreamPage actually consumes) ----
  // Kept loosely typed (`unknown` would be safer but breaks consumer types
  // that already match useUnifiedWebRTC). Both wrappers return the same
  // concrete fields, so structural typing makes this safe in practice.
  remoteStream: MediaStream | null;
  remoteStreams: Record<string, MediaStream>;
  connectionState: RTCPeerConnectionState;
  isConnecting: boolean;
  isStreaming: boolean;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  streamError: any;
  clearStreamError: () => void;
  peerConnectionRef: React.MutableRefObject<RTCPeerConnection | null>;
  sinkNodeIdsRef: React.RefObject<string[]>;
  sinkMidMapRef: React.RefObject<Record<string, string>>;
  sessionId: string | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  startStream: any;
  stopStream: () => void;
  updateVideoTrack: (newStream: MediaStream) => Promise<boolean>;
  updateSourceNodeTrack: (
    nodeId: string,
    newStream: MediaStream
  ) => Promise<boolean>;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  sendParameterUpdate: any;

  // ---- WS-only fields (undefined when transport=webrtc) ----
  wsFps?: Record<string, number>;
  wsBitrate?: Record<string, number>;
  wsLatencyMs?: Record<string, number>;
  wsSinks?: WsStreamNodeInfo[];
}

export function useStreamTransport(
  options?: UseStreamTransportOptions
): StreamTransportResult {
  const transport = useMemo<StreamTransport>(detectActiveTransport, []);

  const webrtc = useUnifiedWebRTC(options);
  const websocket = useUnifiedWebSocket(options);

  if (transport === "websocket") {
    return {
      transport,
      ...websocket,
    } as StreamTransportResult;
  }
  return {
    transport,
    ...webrtc,
  } as StreamTransportResult;
}
