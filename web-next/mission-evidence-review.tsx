import { useEffect, useRef, useState } from "react";
import type { Language, Translate } from "./messages";
import { api, type Transport } from "./stream";
import styles from "./mission-workspace.module.css";

type Tool = "map-maintenance" | "mobile-replay";
type Review = {
  schema_version: 1;
  mode: "dry_run" | "replay";
  effects: "none";
  status?: string;
  reasons?: string[];
  changed_cell_count?: number | null;
  proposed_change_count?: number | null;
  rows?: unknown[];
};
const labels = {
  intro: ["Wczytaj zapis dowodów JSON zgodny z kontraktem API. Analiza odczytuje wskazane rewizje i zwraca raport.", "Load a JSON evidence file matching the API contract. The analysis reads the specified revisions and returns a report.", "JSON-Nachweise nach dem API-Vertrag laden. Die Analyse liest die angegebenen Revisionen und liefert einen Bericht."],
  load: ["Wczytaj dowody (.json)", "Load evidence (.json)", "Nachweise laden (.json)"],
  analyze: ["Przeanalizuj dowody offline", "Analyze evidence offline", "Nachweise offline auswerten"],
  result: ["Szczegóły raportu", "Report details", "Berichtdetails"],
  dry: ["Ocena utrzymania mapy · dry run", "Map maintenance review · dry run", "Kartenpflegeprüfung · Dry Run"],
  replay: ["Analiza zapisu mobilnego", "Mobile evidence replay", "Mobile Aufzeichnungen"],
  changed: ["Zmienione pola", "Changed cells", "Geänderte Felder"],
  proposed: ["Proponowane pola", "Proposed cells", "Vorgeschlagene Felder"],
  records: ["Zapisy", "Records", "Aufzeichnungen"],
} as const;

export function MissionEvidenceReview({ tool, request, t, lang }: Readonly<{
  tool: Tool; request: Transport["request"]; t: Translate; lang: Language;
}>) {
  const index = { pl: 0, en: 1, de: 2 }[lang];
  const word = (key: keyof typeof labels) => labels[key][index];
  const inputRef = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File>();
  const [result, setResult] = useState<Review>();
  const [error, setError] = useState(false);
  const [pending, setPending] = useState(false);
  useEffect(() => () => inputRef.current?.abort(), []);

  async function submit() {
    if (!file || pending) return;
    const controller = new AbortController();
    inputRef.current = controller;
    setPending(true);
    setError(false);
    setResult(undefined);
    try {
      if (!file.size || file.size > 131_072) throw new Error("size");
      const body = await file.text();
      JSON.parse(body);
      if (controller.signal.aborted) return;
      const report = await request<Review>(api + "/perception/" + tool, {
        method: "POST", cache: "no-store", headers: { "Content-Type": "application/json" }, body, signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        if (report.schema_version !== 1 || report.effects !== "none" ||
          report.mode !== (tool === "map-maintenance" ? "dry_run" : "replay")) throw new Error("report");
        setResult(report);
      }
    } catch {
      if (!controller.signal.aborted) setError(true);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }
  return <section className={styles.notice}>
    <h3>{word(tool === "map-maintenance" ? "dry" : "replay")}</h3>
    <p>{word("intro")}</p>
    <div className={styles.row}>
      <label className={styles.file}>{word("load")}<input type="file" accept=".json,application/json" disabled={pending} onChange={event => {
        setFile(event.currentTarget.files?.[0]); setError(false); setResult(undefined);
      }}/></label>
      {file && <small>{file.name}</small>}
    </div>
    <button type="button" disabled={!file || pending} onClick={() => void submit()}>{word("analyze")}</button>
    {pending && <p role="status">{t("loading")}</p>}
    {error && <p role="alert">{t("missionError")}</p>}
    {result && <div role="status">
      {result.status && <strong>{result.status}</strong>}
      {result.reasons?.map(reason => <p key={reason}>{reason}</p>)}
      {result.changed_cell_count != null && <p>{word("changed")} {result.changed_cell_count}</p>}
      {result.proposed_change_count != null && <p>{word("proposed")} {result.proposed_change_count}</p>}
      {result.rows && <p>{word("records")} {result.rows.length}</p>}
      <details><summary>{word("result")}</summary><pre className={styles.review}>{JSON.stringify(result, null, 2)}</pre></details>
    </div>}
  </section>;
}
