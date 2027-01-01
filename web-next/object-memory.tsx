"use client";

import { useEffect, useState } from "react";
import type { Translate } from "./messages";
import type { Transport } from "./stream";
import { objectUrl, readOptions } from "./spatial-objects-contract";

type Memory = {
  object_id: string;
  name: string;
  assigned_room: string | null;
  updated_at: number;
  last_seen_at: number | null;
  source_id: string | null;
  source_name: string | null;
  memory_version?: number;
  confirmed_at?: number | null;
  observed_at?: number | null;
  captured_ms?: number | null;
  capture_clock?: "session_relative" | null;
  last_seen_room?: string | null;
  room_conflict?: boolean;
  room_candidates?: { building_id: string; level_id: string; room_id: string; name: string | null }[];
  room_capture_latest_in_clock?: boolean | null;
  status: "catalog_only" | "confirmed" | "recent" | "conflict";
  observation_history_status?: "available" | "unavailable";
};

function timestamp(ms: number) {
  const date = new Date(ms);
  if (!Number.isFinite(date.getTime())) return null;
  return <time dateTime={date.toISOString()}>{date.toLocaleString(undefined, {
    dateStyle: "short", timeStyle: "short",
  })}</time>;
}

// Key by selection and decision revision at the call site. A snapshot never
// implies that an object is still visible, even when its trace was recent.
export function ObjectMemory({ id, request, t }: Readonly<{
  id: string; request: Transport["request"]; t: Translate;
}>) {
  const [result, setResult] = useState<{id:string; request:Transport["request"]; value:Memory | null}>();
  const value = result?.id === id && result.request === request ? result.value : undefined;
  useEffect(() => {
    const abort = new AbortController();
    void request<Memory>(objectUrl(id) + "/memory", readOptions(abort.signal))
      .then(record => {
        if (!abort.signal.aborted) setResult({id, request, value: record?.object_id === id ? record : null});
      })
      .catch(() => { if (!abort.signal.aborted) setResult({id, request, value: null}); });
    return () => abort.abort();
  }, [id, request]);
  if (value === undefined) return null;
  if (!value || value.object_id !== id) return <small>{t("memoryUnavailable")}</small>;
  const confirmedAt = value.memory_version === 2 ? value.confirmed_at : value.last_seen_at;
  return <div data-object-memory>
    <strong>{value.name}</strong> · {t("memoryAssigned")} {value.assigned_room ?? t("memoryNoRoom")}
    <br />
    {confirmedAt != null && value.source_id ?
      <>
        <span>{t("memoryConfirmed")} · {value.source_name ?? value.source_id} · {t("memoryConfirmationTime")} {timestamp(confirmedAt)}</span>
        <br/><span>{t("memoryObservedRoom")} {value.last_seen_room ?? t("memoryUnknownRoom")}</span>
        <br/><small>{value.observed_at != null ? <>{t("memoryCaptureTime")} {timestamp(value.observed_at)}</> : t("memoryCaptureUnknown")}</small>
        {value.capture_clock === "session_relative" && value.captured_ms != null && <details>
          <summary>{t("mapTechnical")}</summary><small>{t("memorySessionClock")} {value.captured_ms} ms</small>
        </details>}
      </> :
      <span>{t("memoryEntry")} · {timestamp(value.updated_at)} · {t(value.observation_history_status==="unavailable"?"objectObservationsUnavailable":"memoryNoView")}</span>}
    {value.room_conflict ? <>
      <p>{t("memoryRoomConflict")}</p>
      {!!value.room_candidates?.length && <details>
        <summary>{t("memoryRoomCandidates")}</summary>
        <ul>{value.room_candidates.map(room => {
          const scope = [room.building_id, room.level_id, room.room_id].join("/");
          return <li key={JSON.stringify([room.building_id, room.level_id, room.room_id])}>{room.name ? `${room.name} (${scope})` : scope}</li>;
        })}</ul>
      </details>}
    </> : value.status === "conflict" && <p>{t("memoryConflict")}</p>}
    {value.room_capture_latest_in_clock === false && <small>{t("memoryOlderCapture")}</small>}
  </div>;
}
