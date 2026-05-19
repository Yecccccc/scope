import { Terminal } from "lucide-react";

interface StatusBarProps {
  className?: string;
  fps?: number;
  bitrate?: number;
  /**
   * End-to-end delay in milliseconds (capture → display). Only displayed
   * when defined; the WebRTC path doesn't currently surface this so the
   * field stays hidden in that mode.
   */
  latencyMs?: number;
  onLogToggle?: () => void;
  isLogOpen?: boolean;
  logUnreadCount?: number;
  hideMetrics?: boolean;
}

export function StatusBar({
  className = "",
  fps,
  bitrate,
  latencyMs,
  onLogToggle,
  isLogOpen,
  logUnreadCount = 0,
  hideMetrics = false,
}: StatusBarProps) {
  const MetricItem = ({
    label,
    value,
    unit = "",
  }: {
    label: string;
    value: number | string;
    unit?: string;
  }) => (
    <div className="flex items-center gap-1 text-xs">
      <span className="font-medium">{label}:</span>
      <span className="font-mono">
        {value}
        {unit}
      </span>
    </div>
  );

  const formatBitrate = (bps?: number): string => {
    if (bps === undefined || bps === 0) return "N/A";

    if (bps >= 1000000) {
      return `${(bps / 1000000).toFixed(1)} Mbps`;
    } else {
      return `${Math.round(bps / 1000)} kbps`;
    }
  };

  const fpsValue = fps !== undefined && fps > 0 ? fps.toFixed(1) : "N/A";
  const bitrateValue = formatBitrate(bitrate);
  const latencyValue =
    latencyMs !== undefined && Number.isFinite(latencyMs) && latencyMs > 0
      ? `${Math.round(latencyMs)} ms`
      : "N/A";

  return (
    <div
      className={`border-t bg-muted/30 px-6 py-2 flex items-center flex-shrink-0 ${className}`}
    >
      {/* Left: Log toggle */}
      <div className="flex items-center gap-2">
        {onLogToggle && (
          <button
            onClick={onLogToggle}
            className={`flex items-center gap-1 text-xs transition-colors ${
              isLogOpen
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground"
            }`}
            title="Toggle log panel"
          >
            <Terminal className="h-3.5 w-3.5" />
            <span>Logs</span>
            {logUnreadCount > 0 && !isLogOpen && (
              <span className="bg-blue-500 text-white text-[10px] px-1 rounded-full min-w-[16px] text-center leading-4">
                {logUnreadCount > 99 ? "99+" : logUnreadCount}
              </span>
            )}
          </button>
        )}
      </div>

      {/* Right: Metrics */}
      {!hideMetrics && (
        <div className="flex items-center gap-6 ml-auto">
          <MetricItem label="FPS" value={fpsValue} />
          <MetricItem label="Bitrate" value={bitrateValue} />
          {/* In ws mode, latencyMs is passed (possibly undefined-valued) so
              we always show the slot — that way the user can tell apart
              "still warming up" (N/A) from "graph mode hides metrics". The
              webrtc path doesn't pass the prop at all, so the slot stays
              hidden there. */}
          {latencyMs !== undefined ? (
            <MetricItem label="E2E" value={latencyValue} />
          ) : null}
        </div>
      )}
    </div>
  );
}
