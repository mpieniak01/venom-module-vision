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
  status: "catalog_only" | "confirmed" | "recent" | "conflict";
};

function timestamp(ms: number) {
  const date = new Date(ms);
  return <time dateTime={date.toISOString()}>{date.toLocaleString(undefined, {
    dateStyle: "short", timeStyle: "short",
  })}</time>;
}

// Key by selection and decision revision at the call site. A snapshot never
// implies that an object is still visible, even when its trace was recent.
export function ObjectMemory({ id, request, t }: Readonly<{
  id: string; request: Transport["request"]; t: Translate;
}>) {
  const [value, setValue] = useState<Memory | null>();
  useEffect(() => {
    const abort = new AbortController();
    void request<Memory>(objectUrl(id) + "/memory", readOptions(abort.signal))
      .then(record => {
        if (!abort.signal.aborted) setValue(record?.object_id === id ? record : null);
      })
      .catch(() => { if (!abort.signal.aborted) setValue(null); });
    return () => abort.abort();
  }, [id, request]);
  if (value === undefined) return null;
  if (!value || value.object_id !== id) return <small>{t("memoryUnavailable")}</small>;
  return <div data-object-memory>
    <strong>{value.name}</strong> · {t("memoryAssigned")} {value.assigned_room ?? t("memoryNoRoom")}
    <br />
    {value.last_seen_at !== null && value.source_id ?
      <span>{t("memoryConfirmed")} · {value.source_name ?? value.source_id} · {timestamp(value.last_seen_at)}</span> :
      <span>{t("memoryEntry")} · {timestamp(value.updated_at)} · {t("memoryNoView")}</span>}
    {value.status === "conflict" && <p>{t("memoryConflict")}</p>}
  </div>;
}
