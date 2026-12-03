import React, { useMemo, useRef, useState } from "react";

export default function VoltageProfileChart({ profile, ion }) {
  const svgRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);

  const chartData = useMemo(() => {
    if (!profile || profile.length === 0) return null;

    const width = 640;
    const height = 260;
    const pad = { top: 26, right: 24, bottom: 44, left: 58 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const parsedSteps = profile
      .map((pt, index) => ({
        index,
        xStart: Number(pt.x_start),
        xEnd: Number(pt.x_end),
        voltage: Number(pt.voltage_v),
      }))
      .filter(
        (pt) =>
          Number.isFinite(pt.xStart) &&
          Number.isFinite(pt.xEnd) &&
          Number.isFinite(pt.voltage)
      );

    if (parsedSteps.length === 0) return null;

    const xMin = Math.min(...parsedSteps.map((p) => Math.min(p.xStart, p.xEnd)));
    const xMax = Math.max(...parsedSteps.map((p) => Math.max(p.xStart, p.xEnd)));
    const voltages = parsedSteps.map((p) => p.voltage);
    const rawMin = Math.min(...voltages);
    const rawMax = Math.max(...voltages);
    const vMin = rawMin - 0.25;
    const vMax = rawMax + 0.30;

    const xSpan = Math.max(1e-6, xMax - xMin);
    const vSpan = Math.max(1e-6, vMax - vMin);

    const scaleX = (x) => pad.left + ((x - xMin) / xSpan) * plotW;
    const scaleY = (v) => pad.top + plotH - ((v - vMin) / vSpan) * plotH;
    const unscaleX = (px) => xMin + ((px - pad.left) / Math.max(1e-6, plotW)) * xSpan;

    let pathD = "";
    parsedSteps.forEach((pt, idx) => {
      const x0 = scaleX(pt.xStart);
      const x1 = scaleX(pt.xEnd);
      const y = scaleY(pt.voltage);
      pathD += idx === 0 ? `M ${x0} ${y} L ${x1} ${y}` : ` L ${x0} ${y} L ${x1} ${y}`;
    });

    const yTicks = [0, 0.25, 0.5, 0.75, 1];

    return {
      width,
      height,
      pad,
      plotW,
      plotH,
      parsedSteps,
      xMin,
      xMax,
      rawMin,
      rawMax,
      vMin,
      vMax,
      scaleX,
      scaleY,
      unscaleX,
      pathD,
      yTicks,
    };
  }, [profile]);

  if (!chartData) return null;

  const {
    width,
    height,
    pad,
    plotW,
    plotH,
    parsedSteps,
    xMin,
    xMax,
    rawMin,
    rawMax,
    vMin,
    vMax,
    scaleX,
    scaleY,
    unscaleX,
    pathD,
    yTicks,
  } = chartData;

  function handlePointerMove(e) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    const clampedSvgX = Math.max(pad.left, Math.min(pad.left + plotW, svgX));
    const rawX = unscaleX(clampedSvgX);
    const xVal = Math.max(xMin, Math.min(xMax, rawX));

    let matchedStep = parsedSteps[parsedSteps.length - 1];
    for (const step of parsedSteps) {
      const low = Math.min(step.xStart, step.xEnd);
      const high = Math.max(step.xStart, step.xEnd);
      if (xVal >= low - 1e-9 && xVal <= high + 1e-9) {
        matchedStep = step;
        break;
      }
    }

    const px = scaleX(xVal);
    const py = scaleY(matchedStep.voltage);
    const pctX = (px / width) * 100;
    const pctY = (py / height) * 100;

    setHoverInfo({
      x: xVal,
      y: matchedStep.voltage,
      px,
      py,
      pctX,
      pctY,
      stepLabel: `${matchedStep.xStart} – ${matchedStep.xEnd}`,
    });
  }

  return (
    <div
      style={{
        marginTop: 16,
        padding: 14,
        border: "1px solid #cbd5e1",
        borderRadius: 10,
        background: "#ffffff",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          flexWrap: "wrap",
          gap: 8,
          marginBottom: 8,
        }}
      >
        <h4 style={{ margin: 0, color: "#0f172a" }}>
          Voltage Profile: Voltage (V) vs. {ion} Concentration (x)
        </h4>
        <span style={{ fontSize: 12, color: "#475569" }}>
          Range: {rawMin.toFixed(2)} V – {rawMax.toFixed(2)} V
        </span>
      </div>

      <div style={{ position: "relative", maxWidth: 640 }}>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          onPointerMove={handlePointerMove}
          onPointerEnter={handlePointerMove}
          onPointerLeave={() => setHoverInfo(null)}
          style={{
            width: "100%",
            maxWidth: 640,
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
            strokeWidth="1.5"
          />
          <line
            x1={pad.left}
            y1={pad.top + plotH}
            x2={pad.left + plotW}
            y2={pad.top + plotH}
            stroke="#334155"
            strokeWidth="1.5"
          />

          {yTicks.map((t, i) => {
            const val = (vMin + t * (vMax - vMin)).toFixed(2);
            const y = pad.top + plotH - t * plotH;
            return (
              <g key={i}>
                <line
                  x1={pad.left - 4}
                  y1={y}
                  x2={pad.left + plotW}
                  y2={y}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                />
                <line
                  x1={pad.left - 4}
                  y1={y}
                  x2={pad.left}
                  y2={y}
                  stroke="#334155"
                  strokeWidth="1.2"
                />
                <text
                  x={pad.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize="11"
                  fill="#334155"
                >
                  {val}V
                </text>
              </g>
            );
          })}

          {parsedSteps.map((pt, i) => {
            const x = scaleX(pt.xEnd);
            return (
              <text
                key={i}
                x={x}
                y={pad.top + plotH + 18}
                textAnchor="middle"
                fontSize="11"
                fill="#334155"
              >
                {pt.xEnd}
              </text>
            );
          })}

          <path d={pathD} fill="none" stroke="#1d4ed8" strokeWidth="2.5" />

          {hoverInfo && (
            <g pointerEvents="none">
              <line
                x1={hoverInfo.px}
                y1={pad.top}
                x2={hoverInfo.px}
                y2={pad.top + plotH}
                stroke="#0284c7"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
              <line
                x1={pad.left}
                y1={hoverInfo.py}
                x2={hoverInfo.px}
                y2={hoverInfo.py}
                stroke="#0284c7"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
              <circle
                cx={hoverInfo.px}
                cy={hoverInfo.py}
                r="5"
                fill="#1d4ed8"
                stroke="#ffffff"
                strokeWidth="2"
              />
            </g>
          )}

          <text
            x={pad.left + plotW / 2}
            y={height - 6}
            textAnchor="middle"
            fontSize="12"
            fill="#0f172a"
          >
            Working Ion Concentration x ({ion})
          </text>
        </svg>

        {hoverInfo && (
          <div
            style={{
              position: "absolute",
              top: `${Math.max(4, Math.min(62, hoverInfo.pctY - 14))}%`,
              left:
                hoverInfo.pctX > 65
                  ? "auto"
                  : `${Math.max(10, Math.min(64, hoverInfo.pctX + 2.5))}%`,
              right:
                hoverInfo.pctX > 65
                  ? `${Math.max(3, Math.min(65, 100 - hoverInfo.pctX + 2.5))}%`
                  : "auto",
              pointerEvents: "none",
              background: "rgba(15, 23, 42, 0.94)",
              color: "#f8fafc",
              padding: "7px 10px",
              borderRadius: 8,
              fontSize: 12,
              lineHeight: 1.45,
              boxShadow: "0 8px 20px rgba(15, 23, 42, 0.25)",
              border: "1px solid rgba(148, 163, 184, 0.35)",
              zIndex: 10,
              whiteSpace: "nowrap",
            }}
          >
            <div>
              <strong>x ({ion}):</strong> {hoverInfo.x.toFixed(3)}
            </div>
            <div>
              <strong>Voltage (y):</strong> {hoverInfo.y.toFixed(4)} V
            </div>
            <div style={{ fontSize: 10.5, color: "#cbd5e1" }}>
              Step: {hoverInfo.stepLabel}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}