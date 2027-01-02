import {useEffect, useState} from "react";
import {currentActiveResult, captureMs, useCatalogueHistory, dateLabel, mapEqual} from "./spatial-catalogue";
import type {RoomContext} from "./room-context";
import {roomQuery} from "./room-context";
import type {Language, Translate} from "./messages";
import type {LocationValue} from "./spatial-locations";
import type {ReferenceLayout, QuestGroupModel} from "./spatial-reference-layout";
import {api, type Transport} from "./stream";
import styles from "./spatial-workspace.module.css";

type Props = Readonly<{request: Transport["request"]; room: LocationValue; context: RoomContext; t: Translate; lang: Language; onHistory: () => void; refreshEpoch?: number}>;
const labels = {
  pl: {stored:"Zapisane pomiary Quest", used:"Wykorzystane w modelu", latest:"Najnowszy pomiar", saved:"Aktualizacja zapisu pomiaru", newer:"Najnowszy zapisany pomiar nie jest jeszcze uwzględniony w aktualnym modelu.", unknown:"Nie można ustalić wykorzystanych prób.", selected:"Wybrany wariant wizualny", unavailable:"Wariant wizualny niedostępny. Wyświetlany zapis bazowy.", variantError:"Nie udało się odczytać wariantu. Wyświetlany zapis bazowy."},
  en: {stored:"Saved Quest captures", used:"Used in model", latest:"Latest capture", saved:"Capture record updated", newer:"The latest saved capture is yet to be incorporated into the current model.", unknown:"The captures used by the model could not be established.", selected:"Selected visual variant", unavailable:"Visual variant unavailable. Showing the baseline model.", variantError:"Could not read the visual variant. Showing the baseline model."},
  de: {stored:"Gespeicherte Quest-Aufnahmen", used:"Im Modell verwendet", latest:"Neueste Aufnahme", saved:"Aufnahmeprotokoll aktualisiert", newer:"Die neueste gespeicherte Aufnahme ist noch nicht im aktuellen Modell enthalten.", unknown:"Verwendete Aufnahmen nicht bestimmbar.", selected:"Gewählte visuelle Variante", unavailable:"Visuelle Variante nicht verfügbar. Basismodell wird angezeigt.", variantError:"Visuelle Variante nicht lesbar. Basismodell wird angezeigt."},
} as const;

export function ModelCaptureStatus({request, room, context, t, lang, onHistory, refreshEpoch}: Props) {
  const history = useCatalogueHistory(request, room, false, context.context_revision + "/" + (refreshEpoch ?? 0), 0, {context});
  const text = labels[lang];
  if (!history.data) return history.error ? <p role="status">{t("scanReadError")}</p> : null;
  const attempts = [...new Map(history.data.attempts.filter(attempt => attempt.transfer_status === "committed" &&
    attempt.capture_id && attempt.manifest_sha256).map(attempt => [attempt.capture_id + "/" + attempt.manifest_sha256, attempt])).values()];
  const result = currentActiveResult(history.data, context);
  const identities = new Set(result?.accepted_captures.map(item => item.capture_id + "/" + item.manifest_sha256));
  const used = attempts.filter(item => identities.has(item.capture_id + "/" + item.manifest_sha256));
  const time = (attempt: typeof attempts[number]) => {
    const captured = captureMs(attempt);
    return typeof captured === "number" && Number.isFinite(captured) ? captured : attempt.updated_ms;
  };
  const latest = [...attempts].sort((a,b) => time(b) - time(a))[0];
  const newest = latest ? time(latest) : 0;
  const newestUsed = Math.max(0, ...used.map(time));
  const newer = Boolean(result && newestUsed && newest > newestUsed);
  return <section className={styles.captureSummary} data-model-capture-status>
    <div><strong>{text.stored}: {attempts.length}</strong><span>{text.used}: {result ? used.length : "—"}</span>
      {newest > 0 && <small>{Number.isFinite(captureMs(latest)) ? text.latest : text.saved}: {dateLabel(newest,t,lang)}</small>}</div>
    {newer && <span role="status" className={styles.warning}>{text.newer}</span>}
    {!result && attempts.length > 0 && <small>{text.unknown}</small>}
    <button onClick={onHistory}>{t("workspaceReconstructions")}</button>
  </section>;
}

type Variant = {schema_version: 1; status: "baseline" | "selected" | "unavailable"; model: QuestGroupModel | null};
const variantEvent = "venom-vision-visual-variant";
export function notifyVisualVariantChanged(roomKey: string) {
  if (!roomKey) return;
  if (typeof BroadcastChannel !== "undefined") {
    const channel = new BroadcastChannel(variantEvent);
    channel.postMessage(roomKey);
    channel.close();
  } else window.dispatchEvent(new CustomEvent(variantEvent,{detail:roomKey}));
}
export function useVisualVariantInvalidation(roomKey: string) {
  const [epoch,setEpoch] = useState(0);
  useEffect(() => {
    if (!roomKey) return;
    const invalidate = (key:unknown) => {if (key === roomKey) setEpoch(value => value + 1);};
    const local = (event:Event) => invalidate((event as CustomEvent).detail);
    window.addEventListener(variantEvent,local);
    const channel = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel(variantEvent) : undefined;
    if (channel) channel.onmessage = event => invalidate(event.data);
    return () => {window.removeEventListener(variantEvent,local);channel?.close();};
  },[roomKey]);
  return {epoch,reload: () => setEpoch(value => value + 1)};
}
const sha = /^[a-f0-9]{64}$/;
function validVariant(model: QuestGroupModel | null, baseline: QuestGroupModel): model is QuestGroupModel {
  return Boolean(model && sha.test(model.result_id) && sha.test(model.glb_sha256 ?? "") &&
    model.group_id === baseline.group_id && model.group_sha256 === baseline.group_sha256 &&
    mapEqual(model.map_ref, baseline.map_ref) && Number.isFinite(model.colored_vertices) && model.colored_vertices > 0);
}

export function useVisualVariant(request: Transport["request"], room: LocationValue, context: RoomContext | null, active: boolean, lang: Language, refreshEpoch?: number) {
  const baseline = context?.reference_layout?.quest_supplement?.group_model;
  const key = active && baseline && room.building && room.level && room.room ? roomQuery(room).toString() : "";
  const [record,setRecord] = useState<{key:string; revision:string | undefined; request:Transport["request"]; value?:Variant; error?:boolean}>();
  const revision = context?.context_revision;
  const invalidation = useVisualVariantInvalidation(key);
  useEffect(() => {
    if (!key) {setRecord(undefined);return;}
    const controller = new AbortController();
    request<Variant>(api + "/rooms/visual-variant?" + key, {signal:controller.signal,cache:"no-store",redirect:"error"}).then(value => {
      if (value.schema_version !== 1 || !["baseline","selected","unavailable"].includes(value.status)) throw new Error("variant");
      if (!controller.signal.aborted) setRecord({key, revision, request, value});
    }).catch(() => {if (!controller.signal.aborted) setRecord({key, revision, request, error:true});});
    return () => controller.abort();
  }, [request,key,revision,baseline?.result_id,invalidation.epoch,refreshEpoch]);
  const exact = record?.key === key && record.revision === revision && record.request === request ? record : undefined;
  const current = exact?.value;
  const selected = current?.status === "selected" && baseline && validVariant(current.model,baseline) ? current.model : undefined;
  const layout: ReferenceLayout | undefined = context?.reference_layout;
  const visualLayout = selected && layout?.quest_supplement ? {...layout, quest_supplement:{...layout.quest_supplement,group_model:selected}} : layout;
  const text = labels[lang];
  return {layout:visualLayout, note:selected ? text.selected : exact?.error ? text.variantError :
    current && current.status !== "baseline" ? text.unavailable : undefined,reload:invalidation.reload};
}
