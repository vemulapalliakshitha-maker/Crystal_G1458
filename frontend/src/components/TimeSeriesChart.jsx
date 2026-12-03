import React, { useMemo, useRef, useState } from "react";

function formatShortTime(isoStr) {
  if (!isoStr) return "";
  const raw = String(isoStr).trim();
  const d = new Date(raw.endsWith("Z") ? raw : `${raw}Z`);
  if (!Number.isNaN(d.getTime())) {
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  return raw;
}

export default function TimeSeriesChart({ title, series, dataKey, unit, strokeColor = "#0f766e" }) {
  const svgRef = useRef(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  const chart = useMemo(() => {
    if (!series || series.length === 0) return null;

    const width = 340;
    const height = 195;
    const pad = { top: 18, right: 16, bottom: 32, left: 50 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const vals = series.map((s) => Number(s[dataKey])).filter((v) => Number.isFinite(v));
    if (vals.length === 0) return null;

    const minVal = Math.min(...vals);
    const maxVal = Math.max(...vals);
    const span = Math.max(0.1, maxVal - minVal);
    const lo = minVal - span * 0.12;
    const hi = maxVal + span * 0.12;

    const coords = series.map((pt, idx) => {
      const val = Number(pt[dataKey]);
      const x = pad.left + (series.length === 1 ? plotW / 2 : (idx / (series.length - 1)) * plotW);
      const y = pad.top + plotH - ((val - lo) / (hi - lo)) * plotH;
      return {
        idx,
        x,
        y,
        val,
        recordedAt: pt.recorded_at || "",
        readingNum: pt.index ?? idx + 1,
      };
    });

    const pathD = coords
      .map((c, idx) => `${idx === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(" ");

    return { width, height, pad, plotW, plotH, lo, hi, coords, pathD };
  }, [series, dataKey]);

  if (!chart) return null;

  const { width, height, pad, plotW, plotH, lo, hi, coords, pathD } = chart;
  const activePoint = hoverIdx != null && coords[hoverIdx] ? coords[hoverIdx] : null;
  const latestPoint = coords[coords.length - 1];

  function handlePointerMove(e) {
    const svg = svgRef.current;
    if (!svg || coords.length === 0) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;

    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    if (coords.length === 1) {
      setHoverIdx(0);
      return;
    }
    const ratio = Math.max(0, Math.min(1, (svgX - pad.left) / Math.max(1e-6, plotW)));
    const nearest = Math.round(ratio * (coords.length - 1));
    setHoverIdx(Math.max(0, Math.min(coords.length - 1, nearest)));
  }

  return (
    <div
      style={{
        padding: 14,
        border: "1px solid #cbd5e1",
        borderRadius: 12,
        background: "#ffffff",
        minWidth: 0,
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          gap: 8,
          marginBottom: 6,
        }}
      >
        <h4 style={{ margin: 0, color: "#0f172a", fontSize: 14 }}>{title}</h4>
        <span style={{ fontSize: 12, fontWeight: 700, color: strokeColor }}>
          {latestPoint.val.toFixed(dataKey === "temperature" ? 1 : 3)} {unit}
        </span>
      </div>

      <div style={{ position: "relative" }}>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          onPointerMove={handlePointerMove}
          onPointerEnter={handlePointerMove}
          onPointerLeave={() => setHoverIdx(null)}
          style={{
            width: "100%",
            height: "auto",
            display: "block",
            cursor: "crosshair",
            touchAction: "none",
          }}
        >
          <line
            x1={pad.left}
            y1={pad.top}
            x2={pad.left}
            y2={pad.top + plotH}
            stroke="#334155"
            strokeWidth="1.2"
          />
          <line
            x1={pad.left}
            y1={pad.top + plotH}
            x2={pad.left + plotW}
            y2={pad.top + plotH}
            stroke="#334155"
            strokeWidth="1.2"
          />
          <line
            x1={pad.left}
            y1={pad.top + plotH / 2}
            x2={pad.left + plotW}
            y2={pad.top + plotH / 2}
            stroke="#e2e8f0"
            strokeWidth="1"
          />

          <text x={pad.left - 6} y={pad.top + 8} textAnchor="end" fontSize="10" fill="#334155">
            {hi.toFixed(1)}{unit}
          </text>
          <text x={pad.left - 6} y={pad.top + plotH} textAnchor="end" fontSize="10" fill="#334155">
            {lo.toFixed(1)}{unit}
          </text>

          <path d={pathD} fill="none" stroke={strokeColor} strokeWidth="2.3" />

          {activePoint && (
            <g pointerEvents="none">
              <line
                x1={activePoint.x}
                y1={pad.top}
                x2={activePoint.x}
                y2={pad.top + plotH}
                stroke={strokeColor}
                strokeWidth="1.1"
                strokeDasharray="3 3"
              />
              <line
                x1={pad.left}
                y1={activePoint.y}
                x2={activePoint.x}
                y2={activePoint.y}
                stroke={strokeColor}
                strokeWidth="1.1"
                strokeDasharray="3 3"
              />
              <circle
                cx={activePoint.x}
                cy={activePoint.y}
                r="4.5"
                fill={strokeColor}
                stroke="#ffffff"
                strokeWidth="1.8"
              />
            </g>
          )}

          <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" fontSize="11" fill="#334155">
            Recent Readings (1 → {series.length})
          </text>
        </svg>

        {activePoint && (
          <div
            style={{
              position: "absolute",
              top: 6,
              left: activePoint.x / width > 0.55 ? 8 : "auto",
              right: activePoint.x / width > 0.55 ? "auto" : 8,
              pointerEvents: "none",
              background: "rgba(15, 23, 42, 0.94)",
              color: "#f8fafc",
              padding: "6px 9px",
              borderRadius: 8,
              fontSize: 11.5,
              lineHeight: 1.4,
              boxShadow: "0 8px 18px rgba(15, 23, 42, 0.25)",
              border: "1px solid rgba(148, 163, 184, 0.35)",
              zIndex: 10,
              whiteSpace: "nowrap",
            }}
          >
            <div>
              <strong>
                {activePoint.val.toFixed(dataKey === "temperature" ? 2 : 3)} {unit}
              </strong>
            </div>
            <div style={{ fontSize: 10.5, color: "#cbd5e1" }}>
              #{activePoint.readingNum}
              {activePoint.recordedAt ? ` · ${formatShortTime(activePoint.recordedAt)}` : ""}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}