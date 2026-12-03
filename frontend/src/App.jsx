import React, { useEffect, useMemo, useRef, useState } from "react";
import { apiRequest, clearToken, getToken, setToken } from "./api";
import VoltageProfileChart from "./components/VoltageProfileChart";
import TimeSeriesChart from "./components/TimeSeriesChart";
import VirtualESP32Simulator from "./components/VirtualESP32Simulator";

const IONS = ["Li", "Na", "K", "Ca", "Mg", "Zn", "Al", "Y"];

const CHEMISTRY_PAIRS = [
  { charged: "FePO4", discharged: "LiFePO4", ion: "Li", sg: 62 },
  { charged: "Co2SbO6", discharged: "Li3Co2SbO6", ion: "Li", sg: 136 },
  { charged: "FePO4", discharged: "NaFePO4", ion: "Na", sg: 62 },
  { charged: "MoO3", discharged: "MgMoO3", ion: "Mg", sg: 62 },
  { charged: "FePO4", discharged: "KFePO4", ion: "K", sg: 62 },
  { charged: "NiF6", discharged: "K3NiF6", ion: "K", sg: 225 },
  { charged: "Mn2O4", discharged: "LiMn2O4", ion: "Li", sg: 227 },
  { charged: "CoO2", discharged: "LiCoO2", ion: "Li", sg: 166 },
  { charged: "Ni0.8Co0.1Mn0.1O2", discharged: "LiNi0.8Co0.1Mn0.1O2", ion: "Li", sg: 166 },
  { charged: "V2O5", discharged: "LiV2O5", ion: "Li", sg: 59 },
  { charged: "V2O5", discharged: "MgV2O5", ion: "Mg", sg: 59 },
  { charged: "V2O5", discharged: "Zn0.5V2O5", ion: "Zn", sg: 59 },
  { charged: "MnO2", discharged: "ZnMn2O4", ion: "Zn", sg: 141 },
  { charged: "TiS2", discharged: "LiTiS2", ion: "Li", sg: 164 },
  { charged: "TiS2", discharged: "MgTiS2", ion: "Mg", sg: 164 },
  { charged: "FeS2", discharged: "Li2FeS2", ion: "Li", sg: 62 },
  { charged: "MnPO4", discharged: "LiMnPO4", ion: "Li", sg: 62 },
  { charged: "CoPO4", discharged: "LiCoPO4", ion: "Li", sg: 62 },
  { charged: "VOPO4", discharged: "LiVOPO4", ion: "Li", sg: 129 },
  { charged: "Na2FeP2O7", discharged: "Na4FeP2O7", ion: "Na", sg: 14 },
];

const RECENT_CHARGED_KEY = "crystal_recent_charged_v1";
const RECENT_DISCHARGED_KEY = "crystal_recent_discharged_v1";
const THEME_STORAGE_KEY = "crystal_theme_v1";
const SCREEN_STORAGE_KEY = "crystal_screen_v1";

function loadStoredList(key, fallback = []) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string" && x.trim()) : fallback;
  } catch {
    return fallback;
  }
}

function saveStoredList(key, items) {
  try {
    localStorage.setItem(key, JSON.stringify(items.slice(0, 12)));
  } catch {}
}

function prependUnique(list, value, limit = 12) {
  const cleaned = String(value || "").trim();
  if (!cleaned) return list;
  const lower = cleaned.toLowerCase();
  return [cleaned, ...list.filter((item) => item.toLowerCase() !== lower)].slice(0, limit);
}

function rankCandidates(candidates, query, limit = 5) {
  const q = String(query || "").trim().toLowerCase();
  const seen = new Set();
  const prefixMatches = [];
  const subMatches = [];
  const rest = [];

  for (const item of candidates) {
    const val = String(item || "").trim();
    if (!val) continue;
    const key = val.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);

    if (!q) {
      rest.push(val);
    } else if (key.startsWith(q)) {
      prefixMatches.push(val);
    } else if (key.includes(q)) {
      subMatches.push(val);
    }
  }

  return (q ? [...prefixMatches, ...subMatches] : rest).slice(0, limit);
}

function parseProfileFromRow(row) {
  if (!row) return null;
  if (Array.isArray(row.voltage_profile) && row.voltage_profile.length > 0) {
    return row.voltage_profile;
  }
  if (typeof row.profile_json === "string" && row.profile_json.trim()) {
    try {
      const parsed = JSON.parse(row.profile_json);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    } catch {}
  }
  return null;
}

function formatRunTimestamp(ts, fallbackIndex = 0) {
  if (!ts) return `Run #${fallbackIndex + 1}`;
  const raw = String(ts).trim();
  const normalized = raw.includes("T") ? raw : raw.replace(" ", "T");
  const dateObj = new Date(normalized.endsWith("Z") ? normalized : `${normalized}Z`);
  if (!Number.isNaN(dateObj.getTime())) {
    return dateObj.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }
  return raw;
}

function getRunTimestampMs(row, index) {
  if (row?.created_at) {
    const raw = String(row.created_at).trim();
    const normalized = raw.includes("T") ? raw : raw.replace(" ", "T");
    const ms = Date.parse(normalized.endsWith("Z") ? normalized : `${normalized}Z`);
    if (!Number.isNaN(ms)) return ms;
  }
  return Number(row?.id) || -index;
}

function useRevealOnScroll(depKey) {
  useEffect(() => {
    const els = Array.from(document.querySelectorAll(".reveal-block"));
    if (!els.length) return;

    const revealVisible = () => {
      const vh = window.innerHeight || 900;
      els.forEach((el) => {
        const rect = el.getBoundingClientRect();
        if (rect.top < vh * 0.92) {
          el.classList.add("is-visible");
        }
      });
    };

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting || entry.boundingClientRect.top < window.innerHeight) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );

    els.forEach((el) => observer.observe(el));
    revealVisible();
    window.addEventListener("scroll", revealVisible, { passive: true });

    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", revealVisible);
    };
  }, [depKey]);
}

function EyeIcon({ visible }) {
  return visible ? (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
      <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
      <path d="M14.12 14.12a3 3 0 1 1-4.24-4.24" />
      <line x1="1" y1="1" x2="23" y2="23" />
    </svg>
  ) : (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      return saved === "light" || saved === "dark" ? saved : "dark";
    } catch {
      return "dark";
    }
  });

  const [screen, setScreen] = useState(() => {
    try {
      const saved = localStorage.getItem(SCREEN_STORAGE_KEY);
      return ["intro", "auth", "hub", "ps", "iot"].includes(saved) ? saved : "intro";
    } catch {
      return "intro";
    }
  });

  const [authMode, setAuthMode] = useState("login");
  const [user, setUser] = useState(null);
  const [error, setError] = useState("");

  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [hoveredHubCard, setHoveredHubCard] = useState(null);

  const [psTab, setPsTab] = useState("manual");
  const [workingIon, setWorkingIon] = useState("Li");
  const [chargedFormula, setChargedFormula] = useState("FePO4");
  const [dischargedFormula, setDischargedFormula] = useState("LiFePO4");
  const [spaceGroup, setSpaceGroup] = useState(62);
  const [cifFile, setCifFile] = useState(null);
  const [psResult, setPsResult] = useState(null);
  const [psHistory, setPsHistory] = useState([]);
  const [psLoading, setPsLoading] = useState(false);

  const [expandedReactionKeys, setExpandedReactionKeys] = useState([]);
  const [selectedRunByReaction, setSelectedRunByReaction] = useState({});

  const [recentCharged, setRecentCharged] = useState(() =>
    loadStoredList(RECENT_CHARGED_KEY, ["FePO4", "Co2SbO6", "MoO3", "Mn2O4", "V2O5"])
  );
  const [recentDischarged, setRecentDischarged] = useState(() =>
    loadStoredList(RECENT_DISCHARGED_KEY, ["LiFePO4", "Li3Co2SbO6", "NaFePO4", "MgMoO3", "KFePO4"])
  );
  const [activeSuggestField, setActiveSuggestField] = useState(null);
  const chargedBoxRef = useRef(null);
  const dischargedBoxRef = useRef(null);
  const cifInputRef = useRef(null);

  const [iotState, setIotState] = useState({
    connected: false,
    message: "Device Not Connected",
    latest: null,
    series: [],
    alerts: [],
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {}
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(SCREEN_STORAGE_KEY, screen);
    } catch {}
  }, [screen]);

  useRevealOnScroll(screen);

  useEffect(() => {
    if (!getToken()) {
      setScreen((prev) => (prev === "hub" || prev === "ps" || prev === "iot" ? "intro" : prev));
      return;
    }
    apiRequest("/api/auth/me")
      .then((me) => {
        setUser(me);
        setScreen((prev) => (prev === "intro" || prev === "auth" ? "hub" : prev));
      })
      .catch(() => {
        clearToken();
        setScreen((prev) => (prev === "hub" || prev === "ps" || prev === "iot" ? "intro" : prev));
      });
  }, []);

  useEffect(() => {
    if (screen === "ps" && getToken()) {
      loadPsHistory();
    }
    if (screen !== "iot") return;
    let active = true;
    const poll = async () => {
      try {
        const data = await apiRequest("/api/iot/status");
        if (active) setIotState(data);
      } catch {
        if (active) {
          setIotState({ connected: false, message: "Device Not Connected", latest: null, series: [], alerts: [] });
        }
      }
    };
    poll();
    const timer = setInterval(poll, 2000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [screen]);

  useEffect(() => {
    function handleOutsideClick(e) {
      const inCharged = chargedBoxRef.current?.contains(e.target);
      const inDischarged = dischargedBoxRef.current?.contains(e.target);
      if (!inCharged && !inDischarged) {
        setActiveSuggestField(null);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  async function loadPsHistory() {
    try {
      const rows = await apiRequest("/api/ps/history");
      if (Array.isArray(rows)) {
        setPsHistory(rows);
        const histCharged = rows.map((r) => r.charged_formula).filter(Boolean);
        const histDischarged = rows.map((r) => r.discharged_formula).filter(Boolean);
        if (histCharged.length) {
          setRecentCharged((prev) => {
            const merged = [...prev];
            histCharged.forEach((f) => {
              if (!merged.some((x) => x.toLowerCase() === String(f).toLowerCase())) {
                merged.push(String(f).trim());
              }
            });
            saveStoredList(RECENT_CHARGED_KEY, merged);
            return merged.slice(0, 12);
          });
        }
        if (histDischarged.length) {
          setRecentDischarged((prev) => {
            const merged = [...prev];
            histDischarged.forEach((f) => {
              if (!merged.some((x) => x.toLowerCase() === String(f).toLowerCase())) {
                merged.push(String(f).trim());
              }
            });
            saveStoredList(RECENT_DISCHARGED_KEY, merged);
            return merged.slice(0, 12);
          });
        }
      }
    } catch {}
  }

  function recordFormulaSearch(chargedVal, dischargedVal) {
    if (chargedVal && chargedVal.trim()) {
      setRecentCharged((prev) => {
        const next = prependUnique(prev, chargedVal.trim());
        saveStoredList(RECENT_CHARGED_KEY, next);
        return next;
      });
    }
    if (dischargedVal && dischargedVal.trim()) {
      setRecentDischarged((prev) => {
        const next = prependUnique(prev, dischargedVal.trim());
        saveStoredList(RECENT_DISCHARGED_KEY, next);
        return next;
      });
    }
  }

  const groupedHistory = useMemo(() => {
    if (!Array.isArray(psHistory) || psHistory.length === 0) return [];

    const enriched = psHistory.map((row, idx) => ({
      ...row,
      _sortMs: getRunTimestampMs(row, idx),
    }));

    enriched.sort((a, b) => b._sortMs - a._sortMs || Number(b.id || 0) - Number(a.id || 0));

    const map = new Map();
    for (const row of enriched) {
      const ion = String(row.working_ion || "").trim();
      const charged = String(row.charged_formula || "").trim();
      const discharged = String(row.discharged_formula || "").trim();
      const method = String(row.input_method || "").trim();
      const sg = row.space_group != null ? String(row.space_group) : "";
      const reactionKey = `${ion.toLowerCase()}|${charged.toLowerCase()}|${discharged.toLowerCase()}|${method.toLowerCase()}|${sg}`;

      if (!map.has(reactionKey)) {
        map.set(reactionKey, {
          reactionKey,
          working_ion: ion,
          charged_formula: charged,
          discharged_formula: discharged,
          input_method: method,
          space_group: row.space_group,
          crystal_system: row.crystal_system,
          latestRun: row,
          runs: [row],
        });
      } else {
        map.get(reactionKey).runs.push(row);
      }
    }

    return Array.from(map.values()).sort(
      (a, b) => b.latestRun._sortMs - a.latestRun._sortMs
    );
  }, [psHistory]);

  function toggleReactionExpand(reactionKey) {
    setExpandedReactionKeys((prev) =>
      prev.includes(reactionKey)
        ? prev.filter((k) => k !== reactionKey)
        : [...prev, reactionKey]
    );
  }

  const chargedSuggestions = useMemo(() => {
    const c = chargedFormula.trim().toLowerCase();
    const d = dischargedFormula.trim().toLowerCase();
    const typing = activeSuggestField === "charged" && c.length > 0 && c !== d;

    if (!typing) {
      const pairedFromDischarged = CHEMISTRY_PAIRS.filter(
        (pair) => d && pair.discharged.toLowerCase().includes(d)
      ).map((pair) => pair.charged);
      const ionMatching = CHEMISTRY_PAIRS.filter((pair) => pair.ion === workingIon).map((pair) => pair.charged);
      const pool = [...recentCharged, ...pairedFromDischarged, ...ionMatching, ...CHEMISTRY_PAIRS.map((p) => p.charged)];
      return rankCandidates(pool, "", 5);
    }

    const directPaired = CHEMISTRY_PAIRS.filter(
      (pair) => d && pair.discharged.toLowerCase() === d && pair.charged.toLowerCase().includes(c)
    ).map((pair) => pair.charged);
    const allPool = [
      ...directPaired,
      ...recentCharged,
      ...CHEMISTRY_PAIRS.map((p) => p.charged),
    ];
    return rankCandidates(allPool, chargedFormula, 5);
  }, [activeSuggestField, chargedFormula, dischargedFormula, recentCharged, workingIon]);

  const dischargedSuggestions = useMemo(() => {
    const c = chargedFormula.trim().toLowerCase();
    const d = dischargedFormula.trim().toLowerCase();
    const typing = activeSuggestField === "discharged" && d.length > 0 && d !== c;

    if (!typing) {
      const pairedFromCharged = CHEMISTRY_PAIRS.filter(
        (pair) => c && pair.charged.toLowerCase().includes(c)
      ).map((pair) => pair.discharged);
      const ionMatching = CHEMISTRY_PAIRS.filter((pair) => pair.ion === workingIon).map((pair) => pair.discharged);
      const pool = [
        ...pairedFromCharged,
        ...recentDischarged,
        ...ionMatching,
        ...CHEMISTRY_PAIRS.map((p) => p.discharged),
      ];
      return rankCandidates(pool, "", 5);
    }

    const directPaired = CHEMISTRY_PAIRS.filter(
      (pair) => c && pair.charged.toLowerCase() === c && pair.discharged.toLowerCase().includes(d)
    ).map((pair) => pair.discharged);
    const allPool = [
      ...directPaired,
      ...recentDischarged,
      ...CHEMISTRY_PAIRS.map((p) => p.discharged),
    ];
    return rankCandidates(allPool, dischargedFormula, 5);
  }, [activeSuggestField, chargedFormula, dischargedFormula, recentDischarged, workingIon]);

  function selectChargedSuggestion(val) {
    setChargedFormula(val);
    setActiveSuggestField(null);
    const matchedPair = CHEMISTRY_PAIRS.find(
      (p) =>
        p.charged.toLowerCase() === val.toLowerCase() &&
        (!dischargedFormula.trim() || p.discharged.toLowerCase() === dischargedFormula.trim().toLowerCase())
    ) || CHEMISTRY_PAIRS.find((p) => p.charged.toLowerCase() === val.toLowerCase());
    if (matchedPair) {
      setWorkingIon(matchedPair.ion);
      if (!dischargedFormula.trim()) {
        setDischargedFormula(matchedPair.discharged);
      }
      if (matchedPair.sg) {
        setSpaceGroup(matchedPair.sg);
      }
    }
  }

  function selectDischargedSuggestion(val) {
    setDischargedFormula(val);
    setActiveSuggestField(null);
    const matchedPair = CHEMISTRY_PAIRS.find(
      (p) =>
        p.discharged.toLowerCase() === val.toLowerCase() &&
        (!chargedFormula.trim() || p.charged.toLowerCase() === chargedFormula.trim().toLowerCase())
    ) || CHEMISTRY_PAIRS.find((p) => p.discharged.toLowerCase() === val.toLowerCase());
    if (matchedPair) {
      setWorkingIon(matchedPair.ion);
      if (!chargedFormula.trim()) {
        setChargedFormula(matchedPair.charged);
      }
      if (matchedPair.sg) {
        setSpaceGroup(matchedPair.sg);
      }
    }
  }

  async function handleAuthSubmit(e) {
    e.preventDefault();
    setError("");
    try {
      const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
      const payload = authMode === "signup" ? { full_name: fullName, email, password } : { email, password };
      const data = await apiRequest(endpoint, { method: "POST", body: payload });
      setToken(data.access_token);
      setUser(data.user);
      setShowPassword(false);
      setScreen("hub");
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleManualPredict(e) {
    e.preventDefault();
    setError("");
    setActiveSuggestField(null);
    setPsLoading(true);
    try {
      const res = await apiRequest("/api/ps/predict/manual", {
        method: "POST",
        body: {
          working_ion: workingIon,
          charged_formula: chargedFormula,
          discharged_formula: dischargedFormula,
          space_group: Number(spaceGroup),
        },
      });
      setPsResult(res);
      recordFormulaSearch(chargedFormula, dischargedFormula);
      const key = `${workingIon.trim().toLowerCase()}|${chargedFormula.trim().toLowerCase()}|${dischargedFormula.trim().toLowerCase()}|manual|${Number(spaceGroup)}`;
      setSelectedRunByReaction((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
      loadPsHistory();
    } catch (err) {
      setError(err.message);
    } finally {
      setPsLoading(false);
    }
  }

  async function handleCifPredict(e) {
    e.preventDefault();
    if (!cifFile) {
      setError("Please choose a .cif file first.");
      return;
    }
    setError("");
    setActiveSuggestField(null);
    setPsLoading(true);
    try {
      const fd = new FormData();
      fd.append("working_ion", workingIon);
      fd.append("discharged_formula", dischargedFormula);
      fd.append("charged_cif", cifFile);
      const res = await apiRequest("/api/ps/predict/cif", { method: "POST", body: fd, isForm: true });
      setPsResult(res);
      recordFormulaSearch(res?.charged_formula || "", dischargedFormula);
      if (res?.charged_formula) {
        const sg = res.space_group != null ? String(res.space_group) : "";
        const key = `${workingIon.trim().toLowerCase()}|${String(res.charged_formula).trim().toLowerCase()}|${dischargedFormula.trim().toLowerCase()}|cif|${sg}`;
        setSelectedRunByReaction((prev) => {
          const next = { ...prev };
          delete next[key];
          return next;
        });
      }
      loadPsHistory();
    } catch (err) {
      setError(err.message);
    } finally {
      setPsLoading(false);
    }
  }

  function logout() {
    clearToken();
    setUser(null);
    setPsResult(null);
    setExpandedReactionKeys([]);
    setSelectedRunByReaction({});
    setShowPassword(false);
    setHoveredHubCard(null);
    setActiveSuggestField(null);
    setScreen("intro");
  }

  const pageStyle = {
    maxWidth: 1040,
    margin: "0 auto",
    padding: 20,
    fontFamily: "system-ui, -apple-system, sans-serif",
    color: "var(--text)",
    boxSizing: "border-box",
  };
  const cardStyle = {
    padding: 18,
    border: "1px solid var(--border)",
    borderRadius: 12,
    background: "var(--surface)",
    minWidth: 0,
  };
  const grid2Style = {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
    gap: 14,
  };
  const grid3Style = {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
    gap: 12,
  };
  const btnStyle = {
    padding: "9px 16px",
    borderRadius: 8,
    border: "none",
    background: "var(--accent)",
    color: "#ffffff",
    cursor: "pointer",
    fontWeight: 600,
  };
  const subtleBtnStyle = {
    padding: "7px 12px",
    borderRadius: 8,
    border: "1px solid var(--border)",
    background: "var(--surface)",
    color: "var(--text)",
    cursor: "pointer",
    fontWeight: 500,
  };

  if (screen === "intro") {
    const isDark = theme === "dark";

    const accentWordStyle = {
      color: isDark ? "#38bdf8" : "#0284c7",
    };

    const splitRowStyle = {
      display: "grid",
      gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
      gap: 32,
      alignItems: "center",
    };

    const sideFrameStyle = {
      borderRadius: 14,
      overflow: "hidden",
      border: "1px solid var(--border)",
      background: "var(--surface)",
      boxShadow: isDark ? "0 16px 36px rgba(0, 0, 0, 0.35)" : "0 14px 28px rgba(15, 23, 42, 0.08)",
    };

    const sideImgStyle = {
      width: "100%",
      height: 255,
      objectFit: "cover",
      display: "block",
    };

    return (
      <div
        style={{
          minHeight: "100vh",
          background: isDark
            ? "radial-gradient(circle at 18% 8%, rgba(56,189,248,0.16), transparent 42%), radial-gradient(circle at 85% 20%, rgba(45,212,191,0.12), transparent 38%), var(--bg)"
            : "radial-gradient(circle at 18% 8%, rgba(37,99,235,0.10), transparent 42%), radial-gradient(circle at 85% 20%, rgba(13,148,136,0.08), transparent 38%), var(--bg)",
          color: "var(--text)",
        }}
      >
        <header
          style={{
            position: "sticky",
            top: 0,
            zIndex: 30,
            background: "var(--bg-elevated)",
            backdropFilter: "blur(12px)",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div
            style={{
              maxWidth: 1040,
              margin: "0 auto",
              padding: "14px 24px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 16,
              flexWrap: "wrap",
            }}
          >
            <a
              href="#top"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 10,
                fontWeight: 800,
                letterSpacing: "0.06em",
                fontSize: 15,
                color: "var(--text)",
              }}
            >
              <span
                style={{
                  width: 9,
                  height: 9,
                  borderRadius: "50%",
                  background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                  boxShadow: "0 0 12px var(--accent)",
                }}
              />
              CRYSTAL
            </a>

            <nav style={{ display: "flex", gap: 20, fontSize: 13, color: "var(--text-muted)", flexWrap: "wrap" }}>
              <a href="#electrochemistry">Cathode Prediction</a>
              <a href="#hardware-iot">Hardware &amp; IoT</a>
              <a href="#architecture">Workflow</a>
            </nav>

            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => setTheme(isDark ? "light" : "dark")}
                style={{
                  padding: "7px 12px",
                  borderRadius: 999,
                  border: "1px solid var(--border)",
                  background: "var(--surface)",
                  color: "var(--text)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {isDark ? "☀ Light Mode" : "☾ Dark Mode"}
              </button>
              <button
                type="button"
                style={subtleBtnStyle}
                onClick={() => {
                  setAuthMode("login");
                  setShowPassword(false);
                  setError("");
                  setScreen("auth");
                }}
              >
                Login
              </button>
              <button
                type="button"
                style={{
                  padding: "8px 16px",
                  borderRadius: 8,
                  border: "none",
                  background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                  color: "#ffffff",
                  fontWeight: 700,
                  cursor: "pointer",
                }}
                onClick={() => {
                  setAuthMode("signup");
                  setShowPassword(false);
                  setError("");
                  setScreen("auth");
                }}
              >
                Get Started
              </button>
            </div>
          </div>
        </header>

        <main id="top" style={{ maxWidth: 1040, margin: "0 auto", padding: "52px 24px 88px" }}>
          <section className="reveal-block is-visible" style={{ paddingBottom: 56, borderBottom: "1px solid var(--border)" }}>
            <div className="reveal-stagger" style={{ textAlign: "center", marginBottom: 36 }}>
              <p
                style={{
                  margin: "0 0 12px",
                  fontSize: 12,
                  fontWeight: 700,
                  letterSpacing: "0.14em",
                  textTransform: "uppercase",
                  color: isDark ? "#7dd3fc" : "#2563eb",
                }}
              >
                Materials Intelligence · Real-Time Cell Telemetry
              </p>

              <h1
                style={{
                  margin: "0 auto",
                  fontSize: "clamp(2rem, 4.4vw, 3.35rem)",
                  lineHeight: 1.15,
                  letterSpacing: "-0.03em",
                  maxWidth: 880,
                  color: "var(--text)",
                }}
              >
                Where <span style={accentWordStyle}>Crystal Chemistry</span> Meets{" "}
                <span style={accentWordStyle}>Live Battery Diagnostics</span>
              </h1>
            </div>

            <div style={splitRowStyle}>
              <div>
                <p style={{ margin: "0 0 24px", fontSize: 16, lineHeight: 1.8, color: "var(--text-muted)" }}>
                  CRYSTAL unites explainable cathode voltage and intercalation profile prediction with real-time hardware
                  telemetry. Inspect how working-ion concentration, host stoichiometry, and crystal space groups shape cell
                  potentials—then monitor physical cells across voltage, current, temperature, SoC, SoH, and safety
                  alerts.
                </p>

                <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    style={{
                      padding: "11px 20px",
                      borderRadius: 10,
                      border: "none",
                      background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                      color: "#ffffff",
                      fontWeight: 700,
                      fontSize: 14,
                      cursor: "pointer",
                      boxShadow: "0 10px 26px var(--glow)",
                    }}
                    onClick={() => {
                      setAuthMode("login");
                      setShowPassword(false);
                      setError("");
                      setScreen("auth");
                    }}
                  >
                    Open Workspace →
                  </button>
                  <a
                    href="#electrochemistry"
                    style={{
                      padding: "10px 18px",
                      borderRadius: 10,
                      border: "1px solid var(--border)",
                      background: "var(--surface)",
                      color: "var(--text)",
                      fontWeight: 600,
                      fontSize: 14,
                      display: "inline-flex",
                      alignItems: "center",
                    }}
                  >
                    Scroll to Explore ↓
                  </a>
                </div>
              </div>

              <figure style={{ margin: 0 }}>
                <div style={sideFrameStyle}>
                  <img
                    src="/project-overview.webp"
                    alt="CRYSTAL project overview combining cathode crystal chemistry and battery hardware telemetry"
                    style={sideImgStyle}
                  />
                </div>
                <figcaption style={{ marginTop: 8, fontSize: 12.5, color: "var(--text-muted)", textAlign: "center" }}>
                  End-to-end cathode voltage modeling and live hardware telemetry.
                </figcaption>
              </figure>
            </div>
          </section>

          <section id="electrochemistry" className="reveal-block" style={{ padding: "60px 0", borderBottom: "1px solid var(--border)" }}>
            <div className="reveal-stagger" style={{ textAlign: "center", marginBottom: 32 }}>
              <p
                style={{
                  margin: "0 0 8px",
                  fontSize: 12,
                  fontWeight: 700,
                  letterSpacing: "0.12em",
                  textTransform: "uppercase",
                  color: isDark ? "#93c5fd" : "#1d4ed8",
                }}
              >
                01 · Electrode Potential Engine
              </p>
              <h2
                style={{
                  margin: "0 auto",
                  maxWidth: 860,
                  fontSize: "clamp(1.45rem, 2.8vw, 2.05rem)",
                  lineHeight: 1.25,
                  letterSpacing: "-0.02em",
                  color: isDark ? "#bae6fd" : "#0369a1",
                }}
              >
                Ai Based Prediction of Lithium-Ion Battery Cathod Performance Using Explainable Machine Learning
              </h2>
            </div>

            <div style={splitRowStyle}>
              <figure style={{ margin: 0 }}>
                <div style={sideFrameStyle}>
                  <img
                    src="/cathode-prediction.webp"
                    alt="Lithium-ion battery cathode crystal lattice and voltage profile prediction"
                    style={sideImgStyle}
                  />
                </div>
                <figcaption style={{ marginTop: 8, fontSize: 12.5, color: "var(--text-muted)", textAlign: "center" }}>
                  Crystal lattice symmetry and step-wise intercalation voltage profiling.
                </figcaption>
              </figure>

              <div>
                <p style={{ margin: "0 0 14px", fontSize: 15.5, lineHeight: 1.8, color: "var(--text-muted)" }}>
                  When working ions intercalate into a crystalline cathode host, equilibrium electrode voltage reflects the
                  thermodynamic free-energy change across compositional steps (<strong style={{ color: "var(--text)" }}>x</strong>),
                  crystal symmetry (space groups 1–230), and structural motifs.
                </p>
                <p style={{ margin: 0, fontSize: 15.5, lineHeight: 1.8, color: "var(--text-muted)" }}>
                  CRYSTAL evaluates manual charged/discharged formulas or uploaded{" "}
                  <strong style={{ color: "var(--text)" }}>.cif</strong> crystal structures to estimate average voltage,
                  plot step-wise voltage vs. concentration profiles, and save runs to your personal MySQL history.
                </p>
              </div>
            </div>
          </section>

          <section id="hardware-iot" className="reveal-block" style={{ padding: "60px 0", borderBottom: "1px solid var(--border)" }}>
            <div className="reveal-stagger" style={{ textAlign: "center", marginBottom: 32 }}>
              <p
                style={{
                  margin: "0 0 8px",
                  fontSize: 12,
                  fontWeight: 700,
                  letterSpacing: "0.12em",
                  textTransform: "uppercase",
                  color: isDark ? "#5eead4" : "#0f766e",
                }}
              >
                02 · Live Hardware Telemetry
              </p>
              <h2
                style={{
                  margin: "0 auto",
                  maxWidth: 820,
                  fontSize: "clamp(1.45rem, 2.8vw, 2.05rem)",
                  lineHeight: 1.25,
                  letterSpacing: "-0.02em",
                  color: isDark ? "#6ee7b7" : "#047857",
                }}
              >
                Continuous Sensing, Runtime Estimation &amp; Safety Guardrails
              </h2>
            </div>

            <div style={splitRowStyle}>
              <div>
                <p style={{ margin: "0 0 14px", fontSize: 15.5, lineHeight: 1.8, color: "var(--text-muted)" }}>
                  Real cells face fluctuating currents, thermal gradients, and aging. The IoT monitor ingests live
                  telemetry packets, computes instant power and remaining runtime, classifies Charging, Discharging, or
                  Idle states, and flags thermal, voltage, current, or SoH threshold breaches.
                </p>
                <p style={{ margin: 0, fontSize: 15.5, lineHeight: 1.8, color: "var(--text-muted)" }}>
                  Whenever telemetry stops arriving within the timeout window, the interface switches to{" "}
                  <strong style={{ color: "var(--text)" }}>Device Not Connected</strong> so stale or synthetic numbers are
                  never mistaken for live data.
                </p>
              </div>

              <figure style={{ margin: 0 }}>
                <div style={sideFrameStyle}>
                  <img
                    src="/hardware-telemetry.webp"
                    alt="Battery hardware telemetry monitoring setup and sensors"
                    style={sideImgStyle}
                  />
                </div>
                <figcaption style={{ marginTop: 8, fontSize: 12.5, color: "var(--text-muted)", textAlign: "center" }}>
                  Live cell telemetry, power &amp; runtime estimation, and threshold alerts.
                </figcaption>
              </figure>
            </div>
          </section>

          <section id="architecture" className="reveal-block" style={{ paddingTop: 56 }}>
            <div className="reveal-stagger">
              <p
                style={{
                  margin: "0 0 8px",
                  fontSize: 12,
                  fontWeight: 700,
                  letterSpacing: "0.12em",
                  textTransform: "uppercase",
                  color: isDark ? "#c4b5fd" : "#4338ca",
                }}
              >
                03 · Guided Execution Flow
              </p>
              <h2
                style={{
                  margin: "0 0 18px",
                  fontSize: "clamp(1.45rem, 2.8vw, 2.05rem)",
                  letterSpacing: "-0.02em",
                  color: "var(--text)",
                }}
              >
                Built for Clean, Repeatable Experimentation
              </h2>
              <div style={{ display: "flex", flexDirection: "column", gap: 14, fontSize: 15, lineHeight: 1.75, color: "var(--text-muted)" }}>
                <div>
                  <strong style={{ color: "var(--text)" }}>Step 1 — Sign in or register:</strong> Keep your session and
                  prediction history scoped to your account.
                </div>
                <div>
                  <strong style={{ color: "var(--text)" }}>Step 2 — Predict &amp; visualize profiles:</strong> Run
                  manual chemistry or CIF predictions and inspect step-wise voltage behavior.
                </div>
                <div>
                  <strong style={{ color: "var(--text)" }}>Step 3 — Track live hardware:</strong> Stream telemetry and
                  monitor real-time charts and safety alerts.
                </div>
              </div>

              <div style={{ marginTop: 28 }}>
                <button
                  type="button"
                  style={{
                    padding: "12px 24px",
                    borderRadius: 10,
                    border: "none",
                    background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                    color: "#ffffff",
                    fontWeight: 700,
                    fontSize: 14,
                    cursor: "pointer",
                  }}
                  onClick={() => {
                    setAuthMode("signup");
                    setShowPassword(false);
                    setError("");
                    setScreen("auth");
                  }}
                >
                  Create Account to Begin
                </button>
              </div>
            </div>
          </section>
        </main>
      </div>
    );
  }

  if (screen === "auth") {
    const isDark = theme === "dark";
    const isSignup = authMode === "signup";
    const inputStyle = {
      padding: "11px 12px",
      borderRadius: 9,
      border: "1px solid var(--border)",
      background: isDark ? "rgba(15, 23, 42, 0.72)" : "#f8fafc",
      color: "var(--text)",
      fontSize: 14,
      outline: "none",
      boxSizing: "border-box",
      width: "100%",
    };

    return (
      <div
        style={{
          minHeight: "100vh",
          background: isDark
            ? "radial-gradient(circle at 20% 10%, rgba(56,189,248,0.16), transparent 42%), radial-gradient(circle at 85% 20%, rgba(45,212,191,0.12), transparent 38%), var(--bg)"
            : "radial-gradient(circle at 20% 10%, rgba(37,99,235,0.10), transparent 42%), radial-gradient(circle at 85% 20%, rgba(13,148,136,0.08), transparent 38%), var(--bg)",
          color: "var(--text)",
          padding: "24px 20px",
          boxSizing: "border-box",
        }}
      >
        <div
          style={{
            maxWidth: 460,
            margin: "0 auto 24px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <button
            type="button"
            style={subtleBtnStyle}
            onClick={() => {
              setShowPassword(false);
              setError("");
              setScreen("intro");
            }}
          >
            ← Back to Intro
          </button>

          <button
            type="button"
            onClick={() => setTheme(isDark ? "light" : "dark")}
            style={{
              padding: "7px 12px",
              borderRadius: 999,
              border: "1px solid var(--border)",
              background: "var(--surface)",
              color: "var(--text)",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {isDark ? "☀ Light Mode" : "☾ Dark Mode"}
          </button>
        </div>

        <div
          style={{
            maxWidth: 460,
            margin: "0 auto",
            padding: 28,
            borderRadius: 16,
            border: "1px solid var(--border)",
            background: "var(--surface)",
            boxShadow: isDark ? "0 20px 44px rgba(0, 0, 0, 0.36)" : "0 16px 32px rgba(15, 23, 42, 0.08)",
          }}
        >
          <p
            style={{
              margin: "0 0 6px",
              fontSize: 11.5,
              fontWeight: 700,
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              color: isDark ? "#7dd3fc" : "#0284c7",
            }}
          >
            CRYSTAL Workspace Access
          </p>
          <h2 style={{ margin: "0 0 8px", fontSize: 24, letterSpacing: "-0.02em", color: "var(--text)" }}>
            {isSignup ? "Create Account" : "Welcome Back"}
          </h2>
          <p style={{ margin: "0 0 18px", fontSize: 14, lineHeight: 1.6, color: "var(--text-muted)" }}>
            {isSignup
              ? "Sign up to save cathode voltage predictions in MySQL and monitor live battery telemetry."
              : "Log in to access your saved voltage profiles and real-time battery monitoring dashboard."}
          </p>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 6,
              padding: 4,
              borderRadius: 10,
              background: "var(--surface-subtle)",
              border: "1px solid var(--border)",
              marginBottom: 18,
            }}
          >
            <button
              type="button"
              onClick={() => {
                setAuthMode("login");
                setShowPassword(false);
                setError("");
              }}
              style={{
                padding: "8px 10px",
                borderRadius: 7,
                border: "none",
                cursor: "pointer",
                fontWeight: 600,
                fontSize: 13,
                background: !isSignup ? "var(--accent)" : "transparent",
                color: !isSignup ? "#ffffff" : "var(--text-muted)",
              }}
            >
              Login
            </button>
            <button
              type="button"
              onClick={() => {
                setAuthMode("signup");
                setShowPassword(false);
                setError("");
              }}
              style={{
                padding: "8px 10px",
                borderRadius: 7,
                border: "none",
                cursor: "pointer",
                fontWeight: 600,
                fontSize: 13,
                background: isSignup ? "var(--accent)" : "transparent",
                color: isSignup ? "#ffffff" : "var(--text-muted)",
              }}
            >
              Sign Up
            </button>
          </div>

          {error && (
            <p
              style={{
                color: "#ef4444",
                fontWeight: 600,
                fontSize: 13.5,
                margin: "0 0 14px",
                padding: "10px 12px",
                borderRadius: 8,
                background: "rgba(239, 68, 68, 0.10)",
                border: "1px solid rgba(239, 68, 68, 0.28)",
              }}
            >
              {error}
            </p>
          )}

          <form onSubmit={handleAuthSubmit} style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {isSignup && (
              <div>
                <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                  Full Name
                </label>
                <input
                  placeholder="Full Name"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  required
                  style={inputStyle}
                />
              </div>
            )}

            <div>
              <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                Email Address
              </label>
              <input
                type="email"
                placeholder="Email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                style={inputStyle}
              />
            </div>

            <div>
              <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                Password
              </label>
              <div style={{ position: "relative" }}>
                <input
                  type={showPassword ? "text" : "password"}
                  placeholder="Password (min 6 chars)"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  style={{ ...inputStyle, paddingRight: 42 }}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  title={showPassword ? "Hide password" : "Show password"}
                  style={{
                    position: "absolute",
                    right: 8,
                    top: "50%",
                    transform: "translateY(-50%)",
                    background: "transparent",
                    border: "none",
                    color: "var(--text-muted)",
                    cursor: "pointer",
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: 4,
                    borderRadius: 6,
                  }}
                >
                  <EyeIcon visible={showPassword} />
                </button>
              </div>
            </div>

            <button
              type="submit"
              style={{
                padding: "11px 16px",
                borderRadius: 9,
                border: "none",
                background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                color: "#ffffff",
                cursor: "pointer",
                fontWeight: 700,
                fontSize: 14,
                marginTop: 4,
                boxShadow: "0 10px 24px var(--glow)",
              }}
            >
              {isSignup ? "Sign Up & Continue" : "Login"}
            </button>
          </form>

          <p style={{ marginTop: 18, marginBottom: 0, fontSize: 13.5, color: "var(--text-muted)", textAlign: "center" }}>
            {isSignup ? "Already have an account? " : "Need an account? "}
            <button
              type="button"
              style={{ ...subtleBtnStyle, padding: "5px 10px", fontSize: 12.5 }}
              onClick={() => {
                setAuthMode(isSignup ? "login" : "signup");
                setShowPassword(false);
                setError("");
              }}
            >
              {isSignup ? "Login" : "Sign Up"}
            </button>
          </p>
        </div>
      </div>
    );
  }

  if (screen === "hub") {
    const isDark = theme === "dark";

    const hubCardBase = {
      borderRadius: 16,
      border: "1px solid var(--border)",
      background: "var(--surface)",
      overflow: "hidden",
      cursor: "pointer",
      display: "flex",
      flexDirection: "column",
      transition: "transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease",
    };

    const psHovered = hoveredHubCard === "ps";
    const iotHovered = hoveredHubCard === "iot";

    const tagStyle = {
      fontSize: 11.5,
      fontWeight: 600,
      padding: "4px 9px",
      borderRadius: 999,
      background: "var(--surface-subtle)",
      border: "1px solid var(--border)",
      color: "var(--text-muted)",
    };

    return (
      <div
        style={{
          minHeight: "100vh",
          background: isDark
            ? "radial-gradient(circle at 18% 8%, rgba(56,189,248,0.16), transparent 42%), radial-gradient(circle at 85% 20%, rgba(45,212,191,0.12), transparent 38%), var(--bg)"
            : "radial-gradient(circle at 18% 8%, rgba(37,99,235,0.10), transparent 42%), radial-gradient(circle at 85% 20%, rgba(13,148,136,0.08), transparent 38%), var(--bg)",
          color: "var(--text)",
        }}
      >
        <div style={{ ...pageStyle, paddingTop: 24, paddingBottom: 64 }}>
          <header
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 14,
              flexWrap: "wrap",
              paddingBottom: 18,
              borderBottom: "1px solid var(--border)",
            }}
          >
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                <h2 style={{ margin: 0, fontSize: 22, letterSpacing: "-0.02em", color: "var(--text)" }}>
                  Welcome, {user?.full_name}
                </h2>
                <span
                  style={{
                    fontSize: 11.5,
                    fontWeight: 700,
                    padding: "3px 10px",
                    borderRadius: 999,
                    background: isDark ? "rgba(56, 189, 248, 0.14)" : "rgba(2, 132, 199, 0.10)",
                    color: isDark ? "#7dd3fc" : "#0284c7",
                    border: "1px solid var(--border)",
                  }}
                >
                  Authenticated Session
                </span>
              </div>
              {user?.email && (
                <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--text-muted)" }}>{user.email}</p>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => setTheme(isDark ? "light" : "dark")}
                style={{
                  padding: "7px 12px",
                  borderRadius: 999,
                  border: "1px solid var(--border)",
                  background: "var(--surface)",
                  color: "var(--text)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {isDark ? "☀ Light Mode" : "☾ Dark Mode"}
              </button>
              <button type="button" style={subtleBtnStyle} onClick={logout}>
                Logout
              </button>
            </div>
          </header>

          <div style={{ textAlign: "center", maxWidth: 680, margin: "28px auto 26px" }}>
            <p
              style={{
                margin: "0 0 6px",
                fontSize: 12,
                fontWeight: 700,
                letterSpacing: "0.12em",
                textTransform: "uppercase",
                color: isDark ? "#7dd3fc" : "#2563eb",
              }}
            >
              CRYSTAL Command Hub
            </p>
            <h1 style={{ margin: "0 0 8px", fontSize: "clamp(1.5rem, 3vw, 2.1rem)", letterSpacing: "-0.025em", color: "var(--text)" }}>
              Select a Workspace Module
            </h1>
            <p style={{ margin: 0, fontSize: 14.5, lineHeight: 1.65, color: "var(--text-muted)" }}>
              Predict cathode voltages and intercalation profiles from crystal chemistry, or monitor live hardware
              telemetry and safety thresholds.
            </p>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 22 }}>
            <div
              role="button"
              tabIndex={0}
              onClick={() => {
                setError("");
                loadPsHistory();
                setScreen("ps");
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setError("");
                  loadPsHistory();
                  setScreen("ps");
                }
              }}
              onMouseEnter={() => setHoveredHubCard("ps")}
              onMouseLeave={() => setHoveredHubCard(null)}
              style={{
                ...hubCardBase,
                transform: psHovered ? "translateY(-3px)" : "none",
                borderColor: psHovered ? (isDark ? "#38bdf8" : "#0284c7") : "var(--border)",
                boxShadow: psHovered
                  ? isDark
                    ? "0 18px 36px rgba(0, 0, 0, 0.42)"
                    : "0 16px 30px rgba(2, 132, 199, 0.14)"
                  : "none",
              }}
            >
              <img
                src="/cathode-prediction.webp"
                alt="PS Voltage and Profile Predictor"
                style={{ width: "100%", height: 185, objectFit: "cover", display: "block" }}
              />
              <div style={{ padding: 20, display: "flex", flexDirection: "column", flex: 1 }}>
                <p
                  style={{
                    margin: "0 0 6px",
                    fontSize: 11.5,
                    fontWeight: 700,
                    letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    color: isDark ? "#7dd3fc" : "#0284c7",
                  }}
                >
                  Module 01 · Materials ML
                </p>
                <h3 style={{ margin: "0 0 8px", fontSize: 19, color: "var(--text)" }}>
                  PS — Voltage &amp; Profile Predictor
                </h3>
                <p style={{ margin: "0 0 14px", fontSize: 14, lineHeight: 1.65, color: "var(--text-muted)" }}>
                  Run manual stoichiometry or .cif uploads to estimate average electrode voltage, plot concentration
                  voltage profiles, and save runs to MySQL.
                </p>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 18 }}>
                  <span style={tagStyle}>Manual &amp; CIF</span>
                  <span style={tagStyle}>Voltage Curve</span>
                  <span style={tagStyle}>MySQL History</span>
                </div>
                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    style={{ ...btnStyle, width: "100%", padding: "10px 16px" }}
                    onClick={(e) => {
                      e.stopPropagation();
                      setError("");
                      loadPsHistory();
                      setScreen("ps");
                    }}
                  >
                    Open PS Module →
                  </button>
                </div>
              </div>
            </div>

            <div
              role="button"
              tabIndex={0}
              onClick={() => {
                setError("");
                setScreen("iot");
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setError("");
                  setScreen("iot");
                }
              }}
              onMouseEnter={() => setHoveredHubCard("iot")}
              onMouseLeave={() => setHoveredHubCard(null)}
              style={{
                ...hubCardBase,
                transform: iotHovered ? "translateY(-3px)" : "none",
                borderColor: iotHovered ? (isDark ? "#2dd4bf" : "#0d9488") : "var(--border)",
                boxShadow: iotHovered
                  ? isDark
                    ? "0 18px 36px rgba(0, 0, 0, 0.42)"
                    : "0 16px 30px rgba(13, 148, 136, 0.14)"
                  : "none",
              }}
            >
              <img
                src="/hardware-telemetry.webp"
                alt="IoT Battery Monitoring System"
                style={{ width: "100%", height: 185, objectFit: "cover", display: "block" }}
              />
              <div style={{ padding: 20, display: "flex", flexDirection: "column", flex: 1 }}>
                <p
                  style={{
                    margin: "0 0 6px",
                    fontSize: 11.5,
                    fontWeight: 700,
                    letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    color: isDark ? "#5eead4" : "#0f766e",
                  }}
                >
                  Module 02 · Live Diagnostics
                </p>
                <h3 style={{ margin: "0 0 8px", fontSize: 19, color: "var(--text)" }}>
                  IoT — Battery Monitoring System
                </h3>
                <p style={{ margin: "0 0 14px", fontSize: 14, lineHeight: 1.65, color: "var(--text-muted)" }}>
                  Inspect real-time cell voltage, current, temperature, SoC, SoH, power, and runtime with live charts
                  and threshold alerts.
                </p>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 18 }}>
                  <span style={tagStyle}>Live Telemetry</span>
                  <span style={tagStyle}>SoC / SoH / Power</span>
                  <span style={tagStyle}>Safety Alerts</span>
                </div>
                <div style={{ marginTop: "auto" }}>
                  <button
                    type="button"
                    style={{ ...btnStyle, background: "var(--accent-2)", width: "100%", padding: "10px 16px" }}
                    onClick={(e) => {
                      e.stopPropagation();
                      setError("");
                      setScreen("iot");
                    }}
                  >
                    Open IoT Module →
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (screen === "ps") {
    const isDark = theme === "dark";
    const psFieldStyle = {
      width: "100%",
      padding: "9px 11px",
      borderRadius: 8,
      border: "1px solid var(--border)",
      background: isDark ? "rgba(15, 23, 42, 0.72)" : "#f8fafc",
      color: "var(--text)",
      fontSize: 14,
      boxSizing: "border-box",
      outline: "none",
    };

    const dropdownMenuStyle = {
      position: "absolute",
      top: "calc(100% + 4px)",
      left: 0,
      right: 0,
      zIndex: 25,
      borderRadius: 10,
      border: "1px solid var(--border)",
      background: isDark ? "#0f172a" : "#ffffff",
      boxShadow: isDark ? "0 14px 30px rgba(0, 0, 0, 0.5)" : "0 12px 24px rgba(15, 23, 42, 0.14)",
      overflow: "hidden",
    };

    const dropdownItemStyle = {
      width: "100%",
      padding: "8px 12px",
      border: "none",
      borderBottom: "1px solid var(--border)",
      background: "transparent",
      color: "var(--text)",
      textAlign: "left",
      cursor: "pointer",
      fontSize: 13.5,
      display: "flex",
      justifyContent: "space-between",
      alignItems: "center",
    };

    return (
      <div
        style={{
          minHeight: "100vh",
          background: isDark
            ? "radial-gradient(circle at 18% 8%, rgba(56,189,248,0.16), transparent 42%), radial-gradient(circle at 85% 20%, rgba(45,212,191,0.12), transparent 38%), var(--bg)"
            : "radial-gradient(circle at 18% 8%, rgba(37,99,235,0.10), transparent 42%), radial-gradient(circle at 85% 20%, rgba(13,148,136,0.08), transparent 38%), var(--bg)",
          color: "var(--text)",
        }}
      >
        <div style={{ ...pageStyle, paddingTop: 24, paddingBottom: 64 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 18 }}>
            <button type="button" style={subtleBtnStyle} onClick={() => setScreen("hub")}>← Back to Hub</button>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => setTheme(isDark ? "light" : "dark")}
                style={{
                  padding: "7px 12px",
                  borderRadius: 999,
                  border: "1px solid var(--border)",
                  background: "var(--surface)",
                  color: "var(--text)",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {isDark ? "☀ Light Mode" : "☾ Dark Mode"}
              </button>
              <button type="button" style={subtleBtnStyle} onClick={logout}>Logout</button>
            </div>
          </div>

          <div style={{ marginBottom: 18 }}>
            <p
              style={{
                margin: "0 0 6px",
                fontSize: 11.5,
                fontWeight: 700,
                letterSpacing: "0.12em",
                textTransform: "uppercase",
                color: isDark ? "#7dd3fc" : "#0284c7",
              }}
            >
              Module 01 · Materials ML
            </p>
            <h2 style={{ margin: "0 0 6px", fontSize: 24, letterSpacing: "-0.02em", color: "var(--text)" }}>
              PS — Electrode Voltage &amp; Voltage Profile Predictor
            </h2>
            <p style={{ margin: 0, fontSize: 14, color: "var(--text-muted)" }}>
              Estimate average electrode voltage and plot step-wise intercalation voltage profiles from manual chemistry or a .cif structure.
            </p>
          </div>

          {error && (
            <p
              style={{
                color: "#ef4444",
                fontWeight: 600,
                fontSize: 13.5,
                margin: "0 0 14px",
                padding: "10px 12px",
                borderRadius: 8,
                background: "rgba(239, 68, 68, 0.10)",
                border: "1px solid rgba(239, 68, 68, 0.28)",
              }}
            >
              {error}
            </p>
          )}

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
            <button
              type="button"
              onClick={() => setPsTab("manual")}
              style={{
                ...btnStyle,
                background: psTab === "manual" ? "linear-gradient(135deg, var(--accent), var(--accent-2))" : "var(--surface)",
                color: psTab === "manual" ? "#ffffff" : "var(--text-muted)",
                border: psTab === "manual" ? "none" : "1px solid var(--border)",
              }}
            >
              Manual Input
            </button>
            <button
              type="button"
              onClick={() => setPsTab("cif")}
              style={{
                ...btnStyle,
                background: psTab === "cif" ? "linear-gradient(135deg, var(--accent), var(--accent-2))" : "var(--surface)",
                color: psTab === "cif" ? "#ffffff" : "var(--text-muted)",
                border: psTab === "cif" ? "none" : "1px solid var(--border)",
              }}
            >
              CIF File Upload
            </button>
          </div>

          <div style={{ ...cardStyle, padding: 22, borderRadius: 16, overflow: "visible" }}>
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
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <label htmlFor="ps-working-ion" style={{ fontWeight: 600, fontSize: 13.5, color: "var(--text)" }}>
                  Working Ion:
                </label>
                <select
                  id="ps-working-ion"
                  value={workingIon}
                  onChange={(e) => setWorkingIon(e.target.value)}
                  style={{
                    padding: "7px 11px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: isDark ? "rgba(15, 23, 42, 0.72)" : "#f8fafc",
                    color: "var(--text)",
                    fontSize: 13.5,
                    fontWeight: 600,
                  }}
                >
                  {IONS.map((ion) => (
                    <option key={ion} value={ion}>
                      {ion}
                    </option>
                  ))}
                </select>
              </div>
              <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                Click a formula box for recent searches; type for up to 5 paired matches.
              </span>
            </div>

            {psTab === "manual" ? (
              <form onSubmit={handleManualPredict} style={grid2Style}>
                <div ref={chargedBoxRef} style={{ position: "relative" }}>
                  <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                    Charged Formula
                  </label>
                  <input
                    value={chargedFormula}
                    onFocus={() => setActiveSuggestField("charged")}
                    onChange={(e) => {
                      setChargedFormula(e.target.value);
                      setActiveSuggestField("charged");
                    }}
                    autoComplete="off"
                    required
                    style={psFieldStyle}
                  />
                  {activeSuggestField === "charged" && chargedSuggestions.length > 0 && (
                    <div style={dropdownMenuStyle}>
                      {chargedSuggestions.map((item, idx) => (
                        <button
                          key={item}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            selectChargedSuggestion(item);
                          }}
                          style={{
                            ...dropdownItemStyle,
                            borderBottom: idx === chargedSuggestions.length - 1 ? "none" : "1px solid var(--border)",
                          }}
                        >
                          <span style={{ fontWeight: 600 }}>{item}</span>
                          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            {dischargedFormula.trim() ? "Paired" : "Recent / Match"}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div ref={dischargedBoxRef} style={{ position: "relative" }}>
                  <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                    Discharged Formula
                  </label>
                  <input
                    value={dischargedFormula}
                    onFocus={() => setActiveSuggestField("discharged")}
                    onChange={(e) => {
                      setDischargedFormula(e.target.value);
                      setActiveSuggestField("discharged");
                    }}
                    autoComplete="off"
                    required
                    style={psFieldStyle}
                  />
                  {activeSuggestField === "discharged" && dischargedSuggestions.length > 0 && (
                    <div style={dropdownMenuStyle}>
                      {dischargedSuggestions.map((item, idx) => (
                        <button
                          key={item}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            selectDischargedSuggestion(item);
                          }}
                          style={{
                            ...dropdownItemStyle,
                            borderBottom: idx === dischargedSuggestions.length - 1 ? "none" : "1px solid var(--border)",
                          }}
                        >
                          <span style={{ fontWeight: 600 }}>{item}</span>
                          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            {chargedFormula.trim() ? `For ${chargedFormula.trim()}` : "Recent / Match"}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div>
                  <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                    Space Group (1–230)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={230}
                    value={spaceGroup}
                    onChange={(e) => setSpaceGroup(e.target.value)}
                    required
                    style={psFieldStyle}
                  />
                </div>
                <div style={{ display: "flex", alignItems: "end" }}>
                  <button
                    type="submit"
                    disabled={psLoading}
                    style={{
                      padding: "10px 18px",
                      borderRadius: 9,
                      border: "none",
                      background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                      color: "#ffffff",
                      cursor: psLoading ? "not-allowed" : "pointer",
                      fontWeight: 700,
                      fontSize: 14,
                      opacity: psLoading ? 0.75 : 1,
                    }}
                  >
                    {psLoading ? "Predicting..." : "Predict Voltage & Profile"}
                  </button>
                </div>
              </form>
            ) : (
              <form onSubmit={handleCifPredict} style={grid2Style}>
                <div>
                  <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                    Charged Structure (.cif)
                  </label>
                  <input
                    ref={cifInputRef}
                    type="file"
                    accept=".cif"
                    onChange={(e) => setCifFile(e.target.files?.[0] || null)}
                    style={{ display: "none" }}
                  />
                  <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      onClick={() => cifInputRef.current?.click()}
                      style={{
                        padding: "9px 14px",
                        borderRadius: 8,
                        border: "1px solid var(--border)",
                        background: isDark ? "rgba(56, 189, 248, 0.14)" : "rgba(2, 132, 199, 0.10)",
                        color: isDark ? "#7dd3fc" : "#0284c7",
                        fontWeight: 700,
                        fontSize: 13,
                        cursor: "pointer",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 6,
                      }}
                    >
                      <span>{cifFile ? "Change .CIF File" : "Choose .CIF File"}</span>
                    </button>
                    <span
                      style={{
                        fontSize: 13,
                        color: cifFile ? "var(--text)" : "var(--text-muted)",
                        fontWeight: cifFile ? 600 : 400,
                        wordBreak: "break-all",
                      }}
                    >
                      {cifFile ? cifFile.name : "No .cif file selected"}
                    </span>
                  </div>
                </div>
                <div ref={dischargedBoxRef} style={{ position: "relative" }}>
                  <label style={{ display: "block", fontSize: 12.5, fontWeight: 600, marginBottom: 6, color: "var(--text)" }}>
                    Discharged Formula
                  </label>
                  <input
                    value={dischargedFormula}
                    onFocus={() => setActiveSuggestField("discharged")}
                    onChange={(e) => {
                      setDischargedFormula(e.target.value);
                      setActiveSuggestField("discharged");
                    }}
                    autoComplete="off"
                    required
                    style={psFieldStyle}
                  />
                  {activeSuggestField === "discharged" && dischargedSuggestions.length > 0 && (
                    <div style={dropdownMenuStyle}>
                      {dischargedSuggestions.map((item, idx) => (
                        <button
                          key={item}
                          type="button"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            selectDischargedSuggestion(item);
                          }}
                          style={{
                            ...dropdownItemStyle,
                            borderBottom: idx === dischargedSuggestions.length - 1 ? "none" : "1px solid var(--border)",
                          }}
                        >
                          <span style={{ fontWeight: 600 }}>{item}</span>
                          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>Recent / Match</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <div style={{ gridColumn: "1 / -1" }}>
                  <button
                    type="submit"
                    disabled={psLoading}
                    style={{
                      padding: "10px 18px",
                      borderRadius: 9,
                      border: "none",
                      background: "linear-gradient(135deg, var(--accent), var(--accent-2))",
                      color: "#ffffff",
                      cursor: psLoading ? "not-allowed" : "pointer",
                      fontWeight: 700,
                      fontSize: 14,
                      opacity: psLoading ? 0.75 : 1,
                    }}
                  >
                    {psLoading ? "Predicting..." : "Predict Voltage & Profile"}
                  </button>
                </div>
              </form>
            )}
          </div>

          {psResult && (
            <div style={{ marginTop: 18, ...cardStyle, padding: 22, borderRadius: 16 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "baseline",
                  gap: 12,
                  flexWrap: "wrap",
                  marginBottom: 10,
                }}
              >
                <h3 style={{ margin: 0, fontSize: 20, color: "var(--text)" }}>
                  Predicted Average Voltage:{" "}
                  <span style={{ color: isDark ? "#38bdf8" : "#0284c7" }}>
                    {psResult.predicted_average_voltage} V
                  </span>
                </h3>
                <span
                  style={{
                    fontSize: 11.5,
                    fontWeight: 700,
                    padding: "3px 10px",
                    borderRadius: 999,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--border)",
                    color: "var(--text-muted)",
                  }}
                >
                  {psResult.input_method}
                </span>
              </div>

              <p style={{ margin: "0 0 12px", fontSize: 14, color: "var(--text-muted)", lineHeight: 1.6 }}>
                Ion: <b style={{ color: "var(--text)" }}>{psResult.working_ion}</b> | Reaction:{" "}
                <b style={{ color: "var(--text)" }}>
                  {psResult.charged_formula} → {psResult.discharged_formula}
                </b>{" "}
                | Space Group: <b style={{ color: "var(--text)" }}>{psResult.space_group}</b> ({psResult.crystal_system})
              </p>
              <VoltageProfileChart profile={psResult.voltage_profile} ion={psResult.working_ion} />
            </div>
          )}

          <div style={{ marginTop: 18, ...cardStyle, padding: 22, borderRadius: 16, overflowX: "auto" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
              <h3 style={{ margin: 0, fontSize: 17, color: "var(--text)" }}>Saved History (MySQL)</h3>
              <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                {expandedReactionKeys.length > 1 && (
                  <button
                    type="button"
                    onClick={() => setExpandedReactionKeys([])}
                    style={{ ...subtleBtnStyle, padding: "4px 10px", fontSize: 12 }}
                  >
                    Collapse All ({expandedReactionKeys.length})
                  </button>
                )}
                {groupedHistory.length > 0 && (
                  <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Tap multiple rows to compare profiles side-by-side
                  </span>
                )}
              </div>
            </div>

            {groupedHistory.length === 0 ? (
              <p style={{ margin: 0, color: "var(--text-muted)", fontSize: 14 }}>No saved predictions yet.</p>
            ) : (
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13.5 }}>
                <thead>
                  <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border)", color: "var(--text-muted)" }}>
                    <th style={{ padding: "8px 10px" }}>Formula</th>
                    <th style={{ padding: "8px 10px" }}>Latest &amp; Run History</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Predicted Voltage</th>
                  </tr>
                </thead>
                <tbody>
                  {groupedHistory.map((group) => {
                    const isExpanded = expandedReactionKeys.includes(group.reactionKey);
                    const selectedIdx = Math.min(
                      selectedRunByReaction[group.reactionKey] ?? 0,
                      group.runs.length - 1
                    );
                    const activeRun = group.runs[selectedIdx] || group.latestRun;
                    const displayVoltage =
                      activeRun.predicted_average_voltage ?? activeRun.predicted_voltage;

                    const profileData =
                      parseProfileFromRow(activeRun) ||
                      (psResult &&
                        psResult.charged_formula === group.charged_formula &&
                        psResult.discharged_formula === group.discharged_formula &&
                        Number(psResult.predicted_average_voltage) === Number(displayVoltage)
                        ? psResult.voltage_profile
                        : null);

                    return (
                      <React.Fragment key={group.reactionKey}>
                        <tr
                          onClick={() => toggleReactionExpand(group.reactionKey)}
                          style={{
                            borderBottom: isExpanded ? "none" : "1px solid var(--border)",
                            color: "var(--text)",
                            cursor: "pointer",
                            background: isExpanded ? "var(--surface-subtle)" : "transparent",
                          }}
                        >
                          <td style={{ padding: "10px 10px", fontWeight: 600 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                              <span>
                                {group.charged_formula} → {group.discharged_formula}
                              </span>
                              <span
                                style={{
                                  fontSize: 11,
                                  fontWeight: 700,
                                  padding: "2px 7px",
                                  borderRadius: 999,
                                  background: "var(--surface)",
                                  border: "1px solid var(--border)",
                                  color: "var(--text-muted)",
                                }}
                              >
                                {group.working_ion}
                              </span>
                            </div>
                          </td>

                          <td
                            style={{ padding: "10px 10px" }}
                            onClick={(e) => e.stopPropagation()}
                          >
                            {group.runs.length > 1 ? (
                              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                                <select
                                  aria-label={`Prediction timestamps for ${group.charged_formula} to ${group.discharged_formula}`}
                                  value={selectedIdx}
                                  onChange={(e) =>
                                    setSelectedRunByReaction((prev) => ({
                                      ...prev,
                                      [group.reactionKey]: Number(e.target.value),
                                    }))
                                  }
                                  style={{
                                    padding: "5px 8px",
                                    borderRadius: 7,
                                    border: "1px solid var(--border)",
                                    background: isDark ? "rgba(15, 23, 42, 0.72)" : "#f8fafc",
                                    color: "var(--text)",
                                    fontSize: 12,
                                    fontWeight: 500,
                                    cursor: "pointer",
                                  }}
                                >
                                  {group.runs.map((r, rIdx) => {
                                    const v = r.predicted_average_voltage ?? r.predicted_voltage;
                                    const label = formatRunTimestamp(r.created_at, rIdx);
                                    return (
                                      <option key={r.id ?? rIdx} value={rIdx}>
                                        {rIdx === 0 ? `Latest: ${label}` : label} ({v} V)
                                      </option>
                                    );
                                  })}
                                </select>
                                <span
                                  style={{
                                    fontSize: 11,
                                    fontWeight: 700,
                                    padding: "2px 7px",
                                    borderRadius: 999,
                                    background: isDark ? "rgba(56, 189, 248, 0.14)" : "rgba(2, 132, 199, 0.10)",
                                    color: isDark ? "#7dd3fc" : "#0284c7",
                                  }}
                                >
                                  {group.runs.length} runs
                                </span>
                              </div>
                            ) : (
                              <span style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
                                {formatRunTimestamp(group.latestRun.created_at, 0)}
                              </span>
                            )}
                          </td>

                          <td style={{ padding: "10px 10px", textAlign: "right", color: isDark ? "#7dd3fc" : "#0284c7" }}>
                            <b>{displayVoltage} V</b>
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr style={{ borderBottom: "1px solid var(--border)", background: "var(--surface-subtle)" }}>
                            <td colSpan={3} style={{ padding: "12px 14px 16px" }}>
                              <div
                                style={{
                                  display: "flex",
                                  justifyContent: "space-between",
                                  alignItems: "center",
                                  gap: 12,
                                  flexWrap: "wrap",
                                  marginBottom: profileData ? 12 : 0,
                                }}
                              >
                                <div
                                  style={{
                                    display: "flex",
                                    gap: 16,
                                    flexWrap: "wrap",
                                    fontSize: 13,
                                    color: "var(--text-muted)",
                                  }}
                                >
                                  <span>
                                    Method: <strong style={{ color: "var(--text)" }}>{activeRun.input_method}</strong>
                                  </span>
                                  <span>
                                    Working Ion: <strong style={{ color: "var(--text)" }}>{activeRun.working_ion}</strong>
                                  </span>
                                  {activeRun.space_group != null && (
                                    <span>
                                      Space Group:{" "}
                                      <strong style={{ color: "var(--text)" }}>
                                        {activeRun.space_group}
                                        {activeRun.crystal_system ? ` (${activeRun.crystal_system})` : ""}
                                      </strong>
                                    </span>
                                  )}
                                  <span>
                                    Timestamp:{" "}
                                    <strong style={{ color: "var(--text)" }}>
                                      {formatRunTimestamp(activeRun.created_at, selectedIdx)}
                                    </strong>
                                  </span>
                                </div>

                                <button
                                  type="button"
                                  onClick={() => toggleReactionExpand(group.reactionKey)}
                                  style={{ ...subtleBtnStyle, padding: "4px 10px", fontSize: 12 }}
                                >
                                  Hide
                                </button>
                              </div>

                              {profileData ? (
                                <VoltageProfileChart profile={profileData} ion={activeRun.working_ion} />
                              ) : (
                                <p style={{ margin: 0, fontSize: 12.5, color: "var(--text-muted)" }}>
                                  Full step-wise voltage profile is not included in this history payload; re-run to plot the curve.
                                </p>
                              )}
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    );
  }

  const isDark = theme === "dark";
  const latest = iotState.latest;
  const isAbnormal = latest?.battery_status === "Abnormal";

  const voltageAlert = latest ? Number(latest.voltage) > 4.25 || Number(latest.voltage) < 3.0 : false;
  const currentAlert = latest ? Math.abs(Number(latest.current)) > 2.5 : false;
  const tempAlert = latest ? Number(latest.temperature) > 45.0 : false;
  const sohAlert = latest ? Number(latest.soh) < 80.0 : false;

  const metricCardStyle = (warn = false) => ({
    ...cardStyle,
    padding: 16,
    borderRadius: 14,
    borderColor: warn ? (isDark ? "rgba(248, 113, 113, 0.55)" : "#fca5a5") : "var(--border)",
    background: warn
      ? isDark
        ? "rgba(239, 68, 68, 0.08)"
        : "rgba(254, 226, 226, 0.55)"
      : "var(--surface)",
  });

  return (
    <div
      style={{
        minHeight: "100vh",
        background: isDark
          ? "radial-gradient(circle at 18% 8%, rgba(56,189,248,0.16), transparent 42%), radial-gradient(circle at 85% 20%, rgba(45,212,191,0.12), transparent 38%), var(--bg)"
          : "radial-gradient(circle at 18% 8%, rgba(37,99,235,0.10), transparent 42%), radial-gradient(circle at 85% 20%, rgba(13,148,136,0.08), transparent 38%), var(--bg)",
        color: "var(--text)",
      }}
    >
      <div style={{ ...pageStyle, paddingTop: 24, paddingBottom: 64 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
            marginBottom: 18,
          }}
        >
          <button type="button" style={subtleBtnStyle} onClick={() => setScreen("hub")}>
            ← Back to Hub
          </button>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              onClick={() => setTheme(isDark ? "light" : "dark")}
              style={{
                padding: "7px 12px",
                borderRadius: 999,
                border: "1px solid var(--border)",
                background: "var(--surface)",
                color: "var(--text)",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {isDark ? "☀ Light Mode" : "☾ Dark Mode"}
            </button>
            <button type="button" style={subtleBtnStyle} onClick={logout}>
              Logout
            </button>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-start",
            gap: 14,
            flexWrap: "wrap",
            marginBottom: 18,
          }}
        >
          <div>
            <p
              style={{
                margin: "0 0 6px",
                fontSize: 11.5,
                fontWeight: 700,
                letterSpacing: "0.12em",
                textTransform: "uppercase",
                color: isDark ? "#5eead4" : "#0f766e",
              }}
            >
              Module 02 · Live Diagnostics
            </p>
            <h2 style={{ margin: "0 0 6px", fontSize: 24, letterSpacing: "-0.02em", color: "var(--text)" }}>
              IoT — Real-Time Battery Monitoring System
            </h2>
            <p style={{ margin: 0, fontSize: 14, color: "var(--text-muted)" }}>
              {iotState.connected && latest?.recorded_at
                ? `Last packet received: ${formatRunTimestamp(latest.recorded_at, 0)}`
                : "Live telemetry stream with automatic 10-second connection timeout."}
            </p>
          </div>

          <span
            style={{
              padding: "6px 14px",
              borderRadius: 999,
              fontSize: 12,
              fontWeight: 700,
              letterSpacing: "0.03em",
              border: "1px solid var(--border)",
              background: iotState.connected
                ? isDark
                  ? "rgba(34, 197, 94, 0.16)"
                  : "#dcfce7"
                : isDark
                  ? "rgba(239, 68, 68, 0.16)"
                  : "#fee2e2",
              color: iotState.connected
                ? isDark
                  ? "#86efac"
                  : "#166534"
                : isDark
                  ? "#fca5a5"
                  : "#991b1b",
            }}
          >
            {iotState.connected ? `● CONNECTED (${latest?.device_id || "ESP32"})` : "○ DEVICE NOT CONNECTED"}
          </span>
        </div>

        <VirtualESP32Simulator
          isDark={isDark}
          latest={latest}
          onTickSent={() => {
            apiRequest("/api/iot/status").then(setIotState).catch(() => {});
          }}
        />

        {!iotState.connected || !latest ? (
          <div
            style={{
              ...cardStyle,
              padding: 24,
              borderRadius: 16,
              borderColor: isDark ? "rgba(248, 113, 113, 0.45)" : "#fca5a5",
            }}
          >
            <h3 style={{ color: "#ef4444", margin: "0 0 8px", fontSize: 18 }}>Device Not Connected</h3>
            <p style={{ margin: 0, color: "var(--text-muted)", fontSize: 14, lineHeight: 1.65 }}>
              No live telemetry received within the last 10 seconds. Simulation mode is disabled so stale values are never displayed.
            </p>
          </div>
        ) : (
          <>
            <div style={grid3Style}>
              <div
                style={{
                  ...metricCardStyle(isAbnormal),
                  borderColor: isAbnormal
                    ? isDark
                      ? "rgba(248, 113, 113, 0.6)"
                      : "#fca5a5"
                    : isDark
                      ? "rgba(74, 222, 128, 0.45)"
                      : "#86efac",
                }}
              >
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Battery Status</div>
                <div
                  style={{
                    fontSize: 20,
                    fontWeight: 800,
                    color: isAbnormal ? "#ef4444" : "#22c55e",
                    marginTop: 4,
                  }}
                >
                  {latest.battery_status}
                </div>
              </div>

              <div style={metricCardStyle(voltageAlert)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Voltage (3.00–4.25 V)</div>
                <div
                  style={{
                    fontSize: 20,
                    fontWeight: 700,
                    marginTop: 4,
                    color: voltageAlert ? "#ef4444" : "var(--text)",
                  }}
                >
                  {latest.voltage} V
                </div>
              </div>

              <div style={metricCardStyle(currentAlert)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Current ({latest.current_status})</div>
                <div
                  style={{
                    fontSize: 20,
                    fontWeight: 700,
                    marginTop: 4,
                    color: currentAlert ? "#ef4444" : "var(--text)",
                  }}
                >
                  {Math.abs(Number(latest.current)).toFixed(3)} A{" "}
                  <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-muted)" }}>
                    ({latest.current} A raw)
                  </span>
                </div>
              </div>

              <div style={metricCardStyle(tempAlert)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Temperature (≤ 45 °C)</div>
                <div
                  style={{
                    fontSize: 20,
                    fontWeight: 700,
                    marginTop: 4,
                    color: tempAlert ? "#ef4444" : "var(--text)",
                  }}
                >
                  {latest.temperature} °C
                </div>
              </div>

              <div style={metricCardStyle(false)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>State of Charge (SoC)</div>
                <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{latest.soc}%</div>
              </div>

              <div style={metricCardStyle(sohAlert)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>State of Health (SoH ≥ 80%)</div>
                <div
                  style={{
                    fontSize: 20,
                    fontWeight: 700,
                    marginTop: 4,
                    color: sohAlert ? "#f59e0b" : "var(--text)",
                  }}
                >
                  {latest.soh}%
                </div>
              </div>

              <div style={metricCardStyle(false)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Instant Power</div>
                <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{latest.power} W</div>
              </div>

              <div style={metricCardStyle(false)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Operating Mode</div>
                <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{latest.current_status}</div>
              </div>

              <div style={metricCardStyle(false)}>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Remaining Runtime</div>
                <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{latest.remaining_time_min} min</div>
              </div>
            </div>

            <div style={{ ...grid3Style, marginTop: 18 }}>
              <TimeSeriesChart
                title="Voltage vs Time"
                series={iotState.series}
                dataKey="voltage"
                unit="V"
                strokeColor="#1d4ed8"
              />
              <TimeSeriesChart
                title="Current vs Time"
                series={iotState.series}
                dataKey="current"
                unit="A"
                strokeColor="#0f766e"
              />
              <TimeSeriesChart
                title="Temp vs Time"
                series={iotState.series}
                dataKey="temperature"
                unit="°C"
                strokeColor="#b45309"
              />
            </div>

            <div style={{ marginTop: 18, ...cardStyle, padding: 20, borderRadius: 16 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 10,
                  marginBottom: 10,
                }}
              >
                <h3 style={{ margin: 0, fontSize: 17, color: "var(--text)" }}>Safety &amp; Health Alerts</h3>
                <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  {iotState.alerts.length} recent event{iotState.alerts.length === 1 ? "" : "s"}
                </span>
              </div>

              {iotState.alerts.length === 0 ? (
                <p style={{ margin: 0, color: "var(--text-muted)", fontSize: 14 }}>No active alerts.</p>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {iotState.alerts.map((a) => {
                    const isCrit = String(a.severity).toLowerCase() === "critical";
                    return (
                      <div
                        key={a.id}
                        style={{
                          padding: "10px 12px",
                          borderRadius: 10,
                          border: "1px solid var(--border)",
                          background: isCrit
                            ? isDark
                              ? "rgba(239, 68, 68, 0.12)"
                              : "#fef2f2"
                            : isDark
                              ? "rgba(245, 158, 11, 0.12)"
                              : "#fffbeb",
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: 12,
                          flexWrap: "wrap",
                          fontSize: 13.5,
                        }}
                      >
                        <span style={{ color: isCrit ? "#ef4444" : "#f59e0b" }}>
                          <b>[{String(a.severity).toUpperCase()}] {a.alert_type}:</b>{" "}
                          <span style={{ color: "var(--text)" }}>{a.message}</span>
                        </span>
                        {a.created_at && (
                          <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                            {formatRunTimestamp(a.created_at, 0)}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}