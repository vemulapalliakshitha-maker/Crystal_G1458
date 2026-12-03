import React, { useEffect, useRef, useState } from "react";
import { apiRequest } from "../api";

const WOKWI_PROJECT_URL = "https://wokwi.com/projects/477853529065361409";

const DEFAULTS = {
  loadOn: true,
  voltage: 3.9,
  current: -0.85,
  temperature: 31.0,
  soh: 96.5,
};

function computeSocFromVoltage(voltage) {
  // Maps 3.00V -> 0% and 4.20V -> 100% linearly
  const pct = ((Number(voltage) - 3.0) / 1.2) * 100;
  return Number(Math.max(0, Math.min(100, pct)).toFixed(1));
}

export default function VirtualESP32Simulator({ isDark, latest, onTickSent }) {
  const [running, setRunning] = useState(false);
  const [showInfo, setShowInfo] = useState(false);

  const [loadOn, setLoadOn] = useState(DEFAULTS.loadOn);
  const [voltage, setVoltage] = useState(DEFAULTS.voltage);
  const [targetCurrent, setTargetCurrent] = useState(DEFAULTS.current);
  const [temperature, setTemperature] = useState(DEFAULTS.temperature);
  const [soh, setSoh] = useState(DEFAULTS.soh);
  const [simError, setSimError] = useState("");

  const stateRef = useRef({ loadOn, voltage, targetCurrent, temperature, soh });
  stateRef.current = { loadOn, voltage, targetCurrent, temperature, soh };

  const effectiveCurrent = loadOn ? Number(targetCurrent) : 0.0;
  const computedSoc = computeSocFromVoltage(voltage);

  const isCritical =
    running &&
    (Number(temperature) > 45.0 ||
      Number(voltage) > 4.25 ||
      Math.abs(effectiveCurrent) > 2.5);
  const isWarning =
    running && !isCritical && (Number(voltage) < 3.0 || Number(soh) < 80.0);
  const statusText = !running
    ? "OFFLINE"
    : isCritical
    ? "CRITICAL"
    : isWarning
    ? "WARNING"
    : "NORMAL";

  async function sendOneTick() {
    const cur = stateRef.current;
    const appliedCurrent = cur.loadOn ? Number(cur.targetCurrent) : 0.0;
    const appliedVoltage = Number(cur.voltage);
    const appliedTemp = Number(cur.temperature);
    const appliedSoc = computeSocFromVoltage(appliedVoltage);

    try {
      setSimError("");
      await apiRequest("/api/iot/simulate/tick", {
        method: "POST",
        body: {
          device_id: "ESP32_WOKWI_TWIN",
          voltage: Number(appliedVoltage.toFixed(3)),
          current: Number(appliedCurrent.toFixed(3)),
          temperature: Number(appliedTemp.toFixed(2)),
          soc: appliedSoc,
          soh: Number(cur.soh.toFixed(1)),
          load_on: cur.loadOn,
        },
      });
      if (onTickSent) onTickSent();
    } catch (err) {
      setSimError(err.message || "Simulation tick failed");
      setRunning(false);
    }
  }

  useEffect(() => {
    if (!running) return;
    sendOneTick();
    const id = setInterval(sendOneTick, 1500);
    return () => clearInterval(id);
  }, [running]);

  useEffect(() => {
    if (!running) return;
    const debounce = setTimeout(() => {
      sendOneTick();
    }, 150);
    return () => clearTimeout(debounce);
  }, [loadOn, voltage, targetCurrent, temperature]);

  function resetControls() {
    if (!running) return;
    setLoadOn(DEFAULTS.loadOn);
    setVoltage(DEFAULTS.voltage);
    setTargetCurrent(DEFAULTS.current);
    setTemperature(DEFAULTS.temperature);
    setSoh(DEFAULTS.soh);
  }

  const ledStyle = (active, color) => ({
    width: 11,
    height: 11,
    borderRadius: "50%",
    background: active ? color : isDark ? "#1e293b" : "#cbd5e1",
    boxShadow: active ? `0 0 10px ${color}` : "none",
    border: "1px solid rgba(255,255,255,0.2)",
    display: "inline-block",
  });

  const currentModeLabel = !loadOn
    ? "Idle - Switch Open"
    : targetCurrent < -0.05
    ? "Discharging"
    : targetCurrent > 0.05
    ? "Charging"
    : "Idle";

  return (
    <div
      style={{
        padding: 20,
        borderRadius: 16,
        border: "1px solid var(--border)",
        background: "var(--surface)",
        marginBottom: 18,
      }}
    >
      {/* Header Bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
          paddingBottom: 14,
          marginBottom: 16,
          borderBottom: "1px solid var(--border)",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <h3 style={{ margin: 0, fontSize: 17, color: "var(--text)" }}>
              Virtual ESP32 Hardware Digital Twin (Wokwi HIL Mode)
            </h3>
            <span
              style={{
                fontSize: 11,
                fontWeight: 700,
                padding: "3px 9px",
                borderRadius: 999,
                background: running
                  ? "rgba(34, 197, 94, 0.16)"
                  : "var(--surface-subtle)",
                color: running ? "#22c55e" : "var(--text-muted)",
                border: "1px solid var(--border)",
              }}
            >
              {running ? "STREAMING TO MYSQL (1.5s)" : "STANDBY"}
            </span>
          </div>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--text-muted)" }}>
            Emulates ESP32-WROOM-32 + INA219 + DS18B20 + 20×4 I2C LCD firmware directly into the live database pipeline.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            style={{
              padding: "9px 16px",
              borderRadius: 8,
              border: "none",
              background: running
                ? "#d97706"
                : "linear-gradient(135deg, var(--accent), var(--accent-2))",
              color: "#ffffff",
              fontWeight: 700,
              fontSize: 13.5,
              cursor: "pointer",
            }}
          >
            {running ? "Pause Simulation" : "Start Virtual ESP32"}
          </button>

          <a
            href={WOKWI_PROJECT_URL}
            target="_blank"
            rel="noopener noreferrer"
            title="Open the interactive Wokwi ESP32 circuit simulation in a new tab (read-only protected)"
            style={{
              padding: "8px 15px",
              borderRadius: 8,
              border: isDark
                ? "1px solid rgba(56, 189, 248, 0.45)"
                : "1px solid rgba(2, 132, 199, 0.4)",
              background: isDark
                ? "rgba(56, 189, 248, 0.12)"
                : "rgba(2, 132, 199, 0.08)",
              color: isDark ? "#7dd3fc" : "#0284c7",
              fontWeight: 700,
              fontSize: 13.5,
              textDecoration: "none",
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
            }}
          >
            View Circuit ↗
          </a>
        </div>
      </div>

      {simError && (
        <p style={{ color: "#ef4444", fontSize: 13, fontWeight: 600, margin: "0 0 12px" }}>
          {simError}
        </p>
      )}

      {/* Main Two-Column Hardware & Controls Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))",
          gap: 16,
        }}
      >
        {/* Left: Wokwi 20x4 I2C LCD + LEDs + Piezo Buzzer Mirror */}
        <div
          style={{
            padding: 16,
            borderRadius: 12,
            border: "1px solid var(--border)",
            background: isDark ? "rgba(2, 6, 23, 0.65)" : "#f1f5f9",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            gap: 14,
          }}
        >
          <div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 11.5,
                fontWeight: 700,
                color: "var(--text-muted)",
                marginBottom: 8,
              }}
            >
              <span>LCD2004 (I2C 0x27) MIRROR</span>
              <span>INA219 + DS18B20</span>
            </div>

            <div
              style={{
                background: running ? "#052e16" : "#091510",
                color: running ? "#4ade80" : "#4b6356",
                fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
                fontSize: 13.5,
                lineHeight: 1.55,
                padding: "12px 14px",
                borderRadius: 8,
                border: "2px solid #14532d",
                boxShadow: "inset 0 0 18px rgba(0,0,0,0.65)",
                letterSpacing: "0.03em",
              }}
            >
              {running ? (
                <>
                  <div>
                    V: {Number(voltage).toFixed(2)}V &nbsp; I:{" "}
                    {effectiveCurrent.toFixed(2)}A
                  </div>
                  <div>
                    Temp: {Number(temperature).toFixed(1)} C &nbsp; (
                    {loadOn ? "LOAD ON" : "IDLE"})
                  </div>
                  <div>
                    SoC: {computedSoc.toFixed(1)}% &nbsp; SoH:{" "}
                    {Number(soh).toFixed(1)}%
                  </div>
                  <div>Status: {statusText}</div>
                </>
              ) : (
                <>
                  <div>V: --.--V &nbsp; I: --.--A</div>
                  <div>Temp: --.- C &nbsp; (STANDBY)</div>
                  <div>SoC: --.-% &nbsp; SoH: --.-%</div>
                  <div>Status: OFFLINE</div>
                </>
              )}
            </div>
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: 10,
              paddingTop: 8,
              borderTop: "1px solid var(--border)",
              fontSize: 12,
              color: "var(--text-muted)",
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={ledStyle(!isCritical && !isWarning && running, "#22c55e")} />{" "}
              Green (OK)
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={ledStyle(isWarning && running, "#facc15")} />{" "}
              Yellow (Warn)
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={ledStyle(isCritical && running, "#ef4444")} />{" "}
              Red (Fault)
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={ledStyle(loadOn && running, "#f8fafc")} />{" "}
              White (Load)
            </span>
            <span
              style={{
                fontWeight: 700,
                color:
                  (isCritical || isWarning) && running
                    ? "#ef4444"
                    : "var(--text-muted)",
              }}
            >
              Buzzer: {(isCritical || isWarning) && running ? "ACTIVE" : "SILENT"}
            </span>
          </div>
        </div>

        {/* Right: Switch + 3 Manual Input Sliders + Info ('i') & Reset */}
        <div
          style={{
            padding: 16,
            borderRadius: 12,
            border: "1px solid var(--border)",
            background: "var(--surface-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 13,
            opacity: running ? 1 : 0.72,
          }}
        >
          {/* Top Row: Load Switch + Info ('i') & Reset Buttons */}
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: 8,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 13, fontWeight: 700, color: "var(--text)" }}>
                Load Switch (GPIO 26):
              </span>
              <button
                type="button"
                disabled={!running}
                onClick={() => setLoadOn((v) => !v)}
                style={{
                  padding: "6px 13px",
                  borderRadius: 999,
                  border: "none",
                  background: !running
                    ? "#64748b"
                    : loadOn
                    ? "#0d9488"
                    : "#475569",
                  color: "#ffffff",
                  fontWeight: 700,
                  fontSize: 12,
                  cursor: running ? "pointer" : "not-allowed",
                }}
              >
                {loadOn ? "SWITCH: ON" : "SWITCH: OFF"}
              </button>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button
                type="button"
                disabled={!running}
                onClick={resetControls}
                title="Reset sliders to healthy defaults (3.90 V, -0.85 A, 31.0 °C)"
                style={{
                  padding: "5px 10px",
                  borderRadius: 8,
                  border: "1px solid var(--border)",
                  background: "var(--surface)",
                  color: "var(--text)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: running ? "pointer" : "not-allowed",
                }}
              >
                Reset
              </button>
              <button
                type="button"
                onClick={() => setShowInfo((s) => !s)}
                aria-label="How this dashboard works"
                title="How this dashboard works"
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: "50%",
                  border: "1px solid var(--border)",
                  background: showInfo
                    ? "var(--accent)"
                    : isDark
                    ? "rgba(56, 189, 248, 0.16)"
                    : "rgba(2, 132, 199, 0.12)",
                  color: showInfo
                    ? "#ffffff"
                    : isDark
                    ? "#7dd3fc"
                    : "#0284c7",
                  fontWeight: 800,
                  fontSize: 13.5,
                  fontFamily: "Georgia, serif",
                  cursor: "pointer",
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                i
              </button>
            </div>
          </div>

          {!running && (
            <div
              style={{
                fontSize: 12,
                color: isDark ? "#7dd3fc" : "#0284c7",
                background: isDark
                  ? "rgba(56, 189, 248, 0.10)"
                  : "rgba(2, 132, 199, 0.08)",
                border: "1px solid var(--border)",
                borderRadius: 8,
                padding: "6px 10px",
                fontWeight: 600,
              }}
            >
              Click "Start Virtual ESP32" above to unlock the switch and sliders.
            </div>
          )}

          {/* Slider 1: Voltage */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ color: "var(--text-muted)" }}>
                Cell Voltage (Safe: 3.00–4.25 V)
              </span>
              <strong
                style={{
                  color:
                    running && (voltage < 3.0 || voltage > 4.25)
                      ? "#ef4444"
                      : "var(--text)",
                }}
              >
                {Number(voltage).toFixed(2)} V
              </strong>
            </div>
            <input
              type="range"
              min="2.5"
              max="4.5"
              step="0.01"
              value={voltage}
              disabled={!running}
              onChange={(e) => setVoltage(Number(e.target.value))}
              style={{ width: "100%", cursor: running ? "pointer" : "not-allowed" }}
            />
          </div>

          {/* Slider 2: Current */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ color: "var(--text-muted)" }}>
                Current ({currentModeLabel})
              </span>
              <strong
                style={{
                  color:
                    running && Math.abs(effectiveCurrent) > 2.5
                      ? "#ef4444"
                      : "var(--text)",
                }}
              >
                {effectiveCurrent.toFixed(2)} A
              </strong>
            </div>
            <input
              type="range"
              min="-3.5"
              max="3.5"
              step="0.05"
              value={targetCurrent}
              disabled={!running || !loadOn}
              onChange={(e) => setTargetCurrent(Number(e.target.value))}
              style={{
                width: "100%",
                cursor: running && loadOn ? "pointer" : "not-allowed",
              }}
            />
          </div>

          {/* Slider 3: Temperature */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ color: "var(--text-muted)" }}>
                Cell Temperature (Safe: ≤ 45.0 °C)
              </span>
              <strong
                style={{
                  color:
                    running && temperature > 45.0 ? "#ef4444" : "var(--text)",
                }}
              >
                {Number(temperature).toFixed(1)} °C
              </strong>
            </div>
            <input
              type="range"
              min="15.0"
              max="65.0"
              step="0.5"
              value={temperature}
              disabled={!running}
              onChange={(e) => setTemperature(Number(e.target.value))}
              style={{ width: "100%", cursor: running ? "pointer" : "not-allowed" }}
            />
          </div>
        </div>
      </div>

      {/* Expandable Plain-English Guide ('i' button) */}
      {showInfo && (
        <div
          style={{
            marginTop: 16,
            padding: 18,
            borderRadius: 12,
            border: "1px solid var(--border)",
            background: isDark ? "rgba(15, 23, 42, 0.85)" : "#f8fafc",
            fontSize: 13.5,
            lineHeight: 1.65,
            color: "var(--text)",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 10,
              paddingBottom: 8,
              borderBottom: "1px solid var(--border)",
            }}
          >
            <strong style={{ fontSize: 15, color: isDark ? "#7dd3fc" : "#0284c7" }}>
              Quick Guide: How the Circuit Inputs &amp; Dashboard Work
            </strong>
            <button
              type="button"
              onClick={() => setShowInfo(false)}
              style={{
                padding: "4px 10px",
                borderRadius: 6,
                border: "1px solid var(--border)",
                background: "var(--surface)",
                color: "var(--text)",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              Close
            </button>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
              gap: 14,
            }}
          >
            <div>
              <div style={{ fontWeight: 700, marginBottom: 4 }}>1. Hardware Inputs (Switch &amp; 3 Sliders)</div>
              <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-muted)" }}>
                <li>
                  <strong style={{ color: "var(--text)" }}>Load Switch (GPIO 26):</strong> Connects (ON) or disconnects (OFF) the load. When OFF, current drops to <strong>0.00 A (Idle)</strong>.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Voltage (2.50–4.50 V):</strong> Healthy range is <strong>3.00–4.25 V</strong>. Below 3.00 V triggers Low Voltage; above 4.25 V triggers Overvoltage.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Current (-3.50 to +3.50 A):</strong> Negative (<strong>-</strong>) = Discharging; Positive (<strong>+</strong>) = Charging; 0 A = Idle. Safe limit is <strong>±2.50 A</strong>.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Temperature (15–65 °C):</strong> Cell surface temperature. Safe limit is <strong>≤ 45.0 °C</strong>.
                </li>
              </ul>
            </div>

            <div>
              <div style={{ fontWeight: 700, marginBottom: 4 }}>2. Calculated Metrics (The 9 Cards)</div>
              <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-muted)" }}>
                <li>
                  <strong style={{ color: "var(--text)" }}>SoC (State of Charge):</strong> How full the battery is right now (0% at 3.00 V to 100% at 4.20 V), like a fuel gauge.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>SoH (State of Health):</strong> Long-term battery health compared to a brand-new cell (<strong>≥ 80%</strong> is healthy).
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Instant Power (W):</strong> Electrical power flowing in or out (<strong>Power = Voltage × |Current|</strong>).
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Remaining Runtime (min):</strong> Estimated minutes until empty (discharging) or full (charging) at the current load.
                </li>
              </ul>
            </div>

            <div>
              <div style={{ fontWeight: 700, marginBottom: 4 }}>3. LEDs, Live Graphs &amp; Alerts</div>
              <ul style={{ margin: 0, paddingLeft: 18, color: "var(--text-muted)" }}>
                <li>
                  <strong style={{ color: "var(--text)" }}>Status LEDs &amp; Buzzer:</strong> <strong>Green</strong> = Normal; <strong>Yellow</strong> = Warning (low voltage or low SoH); <strong>Red + Buzzer</strong> = Critical fault.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Time-Series Graphs:</strong> Plot recent Voltage, Current, and Temperature readings in real time as you adjust the sliders.
                </li>
                <li>
                  <strong style={{ color: "var(--text)" }}>Safety Alerts &amp; Timeout:</strong> Automatically logs limit breaches. If live data stops for 10 seconds, the system marks the device disconnected.
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}