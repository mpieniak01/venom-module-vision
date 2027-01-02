import { useState } from "react";
import { Activity } from "lucide-react";
import type { Language, Translate } from "./messages";
import { api, type Transport } from "./stream";
import panel from "./vision.module.css";
import styles from "./mission-timeline.module.css";

const labels = {
  title: ["Płynność jazdy", "Motion timeline", "Fahrtverlauf"],
  intro: ["Analiza zapisu jednej jazdy bez połączenia z robotem.", "Analyze one recorded run without connecting to a robot.", "Eine aufgezeichnete Fahrt ohne Roboterverbindung auswerten."],
  file: ["Wczytaj ślad (.json)", "Load trace (.json)", "Fahrtdaten laden (.json)"],
  error: ["Nie udało się odczytać śladu. Sprawdź plik i dostępność Vision.", "Could not analyze this trace. Check the file and Vision availability.", "Auswertung fehlgeschlagen. Datei und Verfügbarkeit von Vision prüfen."],
  rider_journey: ["Rider · Journey", "Rider · Journey", "Rider · Journey"],
  rider_recon: ["Rider · rekonesans", "Rider · reconnaissance", "Rider · Erkundung"],
  loona_supervised: ["Loona · jazda nadzorowana", "Loona · supervised drive", "Loona · überwachte Fahrt"],
  state: ["Stan robota", "Robot state", "Roboterzustand"],
  moving: ["Ruch", "Moving", "In Bewegung"],
  gap: ["Brak obserwacji", "No observation", "Keine Beobachtung"],
  scan: ["Skanowanie", "Scan", "Scan"],
  stabilization: ["Stabilizacja", "Stabilization", "Stabilisierung"],
  obstacle: ["Przeszkoda", "Obstacle", "Hindernis"],
  no_fresh_decision: ["Brak świeżej decyzji", "No fresh decision", "Keine aktuelle Entscheidung"],
  session_lost: ["Utrata sesji", "Session lost", "Sitzungsverlust"],
  takeover: ["Przejęcie", "Takeover", "Übernahme"],
  goal: ["Cel", "Goal", "Ziel"],
  unknown: ["Postój bez znanej przyczyny", "Unexplained stop", "Halt ohne bekannte Ursache"],
  stops: ["Postoje", "Stops", "Halte"],
  unplanned: ["Nieplanowane postoje", "Unplanned stops", "Ungeplante Halte"],
  exposure_ms: ["Ekspozycja", "Exposure", "Belichtung"],
  received_ms: ["Odbiór", "Received", "Empfang"],
  inference_ms: ["Koniec inferencji", "Inference complete", "Inferenz abgeschlossen"],
  decision_ms: ["Decyzja", "Decision", "Entscheidung"],
  observed_ms: ["Obserwacja", "Observation", "Beobachtung"],
  stop_requests_ms: ["Żądanie STOP", "STOP request", "STOP-Anforderung"],
  pause_ms: ["Długość postoju", "Stop duration", "Haltedauer"],
  decision_age_ms: ["Wiek obrazu przy decyzji", "Frame age at decision", "Bildalter bei Entscheidung"],
  decision_interval_ms: ["Odstęp między decyzjami", "Decision interval", "Entscheidungsintervall"],
  exposure_to_observation_ms: ["Ekspozycja → obserwacja", "Exposure → observation", "Belichtung → Beobachtung"],
  lease_margin_ms: ["Zapas do wygaśnięcia", "Time until expiry", "Zeit bis zum Ablauf"],
} as const;

function translateTrace(lang: Language) {
  const column = { pl: 0, en: 1, de: 2 }[lang];
  return (key: keyof typeof labels) => labels[key][column];
}

const stages = ["exposure_ms", "received_ms", "inference_ms", "decision_ms", "observed_ms"] as const;
const metrics = ["pause_ms", "decision_age_ms", "decision_interval_ms", "exposure_to_observation_ms", "lease_margin_ms"] as const;
const colors = {
  moving: "#50e0c3", gap: "#60748b", scan: "#7fbaff", stabilization: "#c5a5ff",
  obstacle: "#ff906b", no_fresh_decision: "#ffcf70", session_lost: "#ef7a9e",
  takeover: "#86d9ff", goal: "#cef484", unknown: "#e7f2ff",
};
type Reason = Exclude<keyof typeof colors, "moving" | "gap">;
type Trace = {
  mode: "rider_journey" | "rider_recon" | "loona_supervised";
  session_id: string;
  started_ms: number;
  ended_ms: number;
  distance_m: number;
  moving_ms: number;
  moving_fraction: number;
  unobserved_ms: number;
  stop_count: number;
  unplanned_stop_count: number;
  unplanned_stops_per_m: number | null;
  stop_ms_by_reason: Partial<Record<Reason, number>>;
  stop_requests_ms: number[];
  spans: { state: "moving" | "stopped" | "unknown"; start_ms: number; end_ms: number; reason: Reason | null }[];
  decisions: Record<typeof stages[number], number | null>[];
} & Record<typeof metrics[number], { count: number; p50: number | null; p95: number | null; p99: number | null }>;
type Props = { t: Translate; lang: Language; request: Transport["request"]; expanded?: boolean };

function Chart({ trace, lang }: Readonly<{trace: Trace; lang: Language}>) {
  const local = translateTrace(lang);
  const number = new Intl.NumberFormat(lang, { maximumFractionDigits: 2 });
  const fmt = (n: number | null) => n === null ? "—" : number.format(n);
  const duration = trace.ended_ms - trace.started_ms;
  const x = (ms: number) => 1000 * (ms - trace.started_ms) / duration;
  const legend = { moving: trace.moving_ms, gap: trace.unobserved_ms, ...trace.stop_ms_by_reason };
  // A single SVG path per lane keeps large traces compact without dropping events.
  const lanes = [...stages, "stop_requests_ms"] as const;
  return <section className={styles.chart} aria-label={local("title")}>
    <div className={panel.mapDetails}>
      <strong>{local(trace.mode)} · {trace.session_id}</strong>
      <span>{fmt(trace.distance_m)} m</span>
      <span>{local("moving")} · {fmt(trace.moving_fraction * 100)}%</span>
      <span>{local("stops")} · {trace.stop_count}</span>
      <span>{local("unplanned")} · {trace.unplanned_stop_count} ({fmt(trace.unplanned_stops_per_m)} / m)</span>
    </div>
    <div className={styles.axis}>
      <div className={styles.scale}><span>0</span><span>{fmt(duration / 2)}</span><span>{fmt(duration)} ms</span></div>
      <span>{local("state")}</span>
      <svg viewBox="0 0 1000 1" preserveAspectRatio="none" className={styles.states} aria-label={local("state")} role="img">
        {trace.spans.map(span => {
          const key = span.reason ?? (span.state === "moving" ? "moving" : "gap");
          return <rect key={span.start_ms} x={x(span.start_ms)} width={x(span.end_ms) - x(span.start_ms)} height={1}
            fill={colors[key]} data-span={key}>
            <title>{local(key)} · {fmt(span.start_ms - trace.started_ms)}–{fmt(span.end_ms - trace.started_ms)} ms</title>
          </rect>;
        })}
      </svg>
      {lanes.map(lane => {
        const times = lane === "stop_requests_ms" ? trace.stop_requests_ms : trace.decisions.map(d => d[lane]);
        const marks = times.filter(ms => typeof ms === "number");
        return <div key={lane} className={styles.lane}>
          <span>{local(lane)} ({marks.length})</span>
          <svg aria-hidden="true" viewBox="0 0 1000 1" preserveAspectRatio="none">
            <path data-lane={lane} d={marks.map(ms => "M" + x(ms) + " 0V1").join("")}
              vectorEffect="non-scaling-stroke" stroke={lane === "stop_requests_ms" ? "#ff906b" : "#7fbaff"} strokeWidth={2}/>
          </svg>
        </div>;
      })}
    </div>
    <div className={styles.legend}>
      {(Object.keys(legend) as (keyof typeof colors)[]).map(key =>
        <span key={key}><i style={{ backgroundColor: colors[key] }}/>{local(key)} · {fmt(legend[key] ?? 0)} ms</span>)}
    </div>
    <div className={styles.stats}>
      <table>
        <thead><tr><th scope="col">ms</th><th scope="col">N</th><th scope="col">p50</th><th scope="col">p95</th><th scope="col">p99</th></tr></thead>
        <tbody>{metrics.map(metric => {
          const dist = trace[metric];
          return <tr key={metric}><th scope="row">{local(metric)}</th><td>{dist.count}</td>
            <td>{fmt(dist.p50)}</td><td>{fmt(dist.p95)}</td><td>{fmt(dist.p99)}</td></tr>;
        })}</tbody>
      </table>
    </div>
  </section>;
}

export function MissionTimeline({ t, lang, request, expanded }: Readonly<Props>) {
  const [trace, setTrace] = useState<Trace>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  const local = translateTrace(lang);
  async function load(file: File) {
    setPending(true);
    setTrace(undefined);
    setError(false);
    try {
      if (!file.size || file.size > 12 * 1024 * 1024) throw Error("invalid_size");
      const body = await file.text();
      const input = JSON.parse(body);
      if (!Array.isArray(input.spans) || !input.session_id || !input.mode) throw Error("invalid_trace");
      const result = await request<Trace>(api + "/missions/trace", {
        method: "POST", headers: { "Content-Type": "application/json" }, body,
      });
      if (result.mode !== input.mode || result.session_id !== input.session_id ||
        !Array.isArray(result.spans) || !metrics.every(metric => result[metric])) throw Error("invalid_result");
      setTrace(result);
    } catch {
      setError(true);
    } finally {
      setPending(false);
    }
  }

  return <details className={panel.sources} open={expanded}>
    <summary><span className={panel.mapTitle}><Activity size={18}/>{local("title")}</span></summary>
    <div className={styles.controls}>
      <p>{local("intro")}</p>
      <label className={styles.file}>{local("file")}
        <input type="file" accept=".json,application/json" disabled={pending} onChange={event => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) void load(file);
        }}/>
      </label>
      {trace && <button type="button" onClick={() => setTrace(undefined)}>{t("replayClear")}</button>}
      {pending && <p role="status">{t("loading")}</p>}
      {error && <p role="alert">{local("error")}</p>}
    </div>
    {trace && <Chart lang={lang} trace={trace}/>}
  </details>;
}
