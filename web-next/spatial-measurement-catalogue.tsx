import {useLocationNames} from "./spatial-locations";
import {Fragment, useEffect, useState} from "react";
import {RawArtifacts, validBundle} from "./spatial-comprehensive-scan";
import {catalogueText, catalogueRoom, type CatalogueProps, type CatalogueSession, type CatalogueAttempt, currentActiveResult, mapEqual, useCatalogueHistory, byDate, dateLabel, captureMs, bytesLabel, CatalogueSortField, type CatalogueSort, readCatalogue, sessionPath, validMapRef, catalogueStatus} from "./spatial-catalogue";
import {api} from "./stream";
import type {MapReference} from "./room-context";
import styles from "./vision.module.css";
import roomStyles from "./spatial-workspace.module.css";

const sources = {quest:"scanQuest", h40:"scanH40", usb:"scanUsb"} as const;
const modalities = {scene:"scanModalityScene", rgb:"scanModalityRgb", depth:"scanModalityDepth", trajectory:"scanModalityTrajectory", calibration:"scanModalityCalibration", observations:"scanModalityObservations"} as const;

export function MeasurementCatalogue({request,t,lang,room,context,onOpenSession,onOpenMap,renderPreview,initialSession}: Readonly<CatalogueProps & {onOpenMaps?:()=>void; calibrationTools?:React.ReactNode; mapTools?:React.ReactNode}>) {
  const labels = catalogueText[lang];
  const locationName = useLocationNames();
  const [sort,setSort] = useState<CatalogueSort>("newest");
  const [allRooms,setAllRooms] = useState(false);
  const [sourceFilter,setSource] = useState("");
  const [modalityFilter,setModality] = useState("");
  const [statusFilter,setStatus] = useState("");
  const [usageFilter,setUsage] = useState("");
  const [from,setFrom] = useState("");
  const [to,setTo] = useState("");
  const [selectedId,setSelected] = useState(initialSession ?? "");
  const [detail,setDetail] = useState<{id:string; session?:CatalogueSession; failed?:boolean}>();
  const [published,setPublished] = useState<{id:string; request:CatalogueProps["request"]; refs:MapReference[]}>();
  const [geometry,setGeometry] = useState("");
  const history = useCatalogueHistory(request,room,allRooms,context?.context_revision,0,{context});
  const active = currentActiveResult(history.data,context);
  const attempts = new Map((history.data?.attempts ?? []).map(item => [item.session_id,item]));
  const layout = context?.reference_layout;
  const refs = [layout?.quest,layout?.h40,layout?.quest_supplement?.root?.map,layout?.quest_supplement?.latest?.map];
  function usage(session:CatalogueSession, attempt?:CatalogueAttempt) {
    if (session.building_id !== context?.room.building_id || session.level_id !== context?.room.level_id || session.room_id !== context?.room.room_id) return "unknown";
    if (session.sources.some(source => refs.some(ref => mapEqual(ref,source.map)))) return "used";
    if (active && attempt?.capture_id && attempt.manifest_sha256) return active.accepted_captures.some(value => value.capture_id === attempt.capture_id && value.manifest_sha256 === attempt.manifest_sha256) ? "used" : "unused";
    return "unknown";
  }
  const visible = (history.data?.sessions ?? []).filter(session => {
    const attempt = attempts.get(session.session_id);
    const date = captureMs(attempt);
    return (!sourceFilter || session.sources.some(source => source.source === sourceFilter)) &&
      (!modalityFilter || Boolean(attempt?.modality_counts?.[modalityFilter as keyof typeof modalities]?.total)) &&
      (!statusFilter || (attempt?.transfer_status ?? session.status) === statusFilter) &&
      (!usageFilter || usage(session,attempt) === usageFilter) &&
      (!from || (date != null && date >= new Date(from + "T00:00:00").getTime())) &&
      (!to || (date != null && date <= new Date(to + "T23:59:59.999").getTime()));
  }).sort((a,b) => byDate(captureMs(attempts.get(a.session_id)) ?? a.created_ms,captureMs(attempts.get(b.session_id)) ?? b.created_ms,sort));
  const groups = new Map<string,CatalogueSession[]>();
  for (const item of visible) {
    const id = item.parent_session_id ?? item.session_id;
    groups.set(id,[...(groups.get(id) ?? []),item]);
  }
  const selected = visible.find(item => item.session_id === selectedId);
  const activeId = selected?.session_id;
  useEffect(() => {
    if (!activeId) return;
    const controller = new AbortController();
    request<CatalogueSession>(sessionPath(activeId),readCatalogue(controller.signal)).then(session => {
      if (session.session_id !== activeId || !Array.isArray(session.sources)) throw new Error("scan_detail");
      if (!controller.signal.aborted) setDetail({id:activeId,session});
    }).catch(() => {if (!controller.signal.aborted) setDetail({id:activeId,failed:true});});
    return () => controller.abort();
  },[request,activeId,history.data]);
  useEffect(() => {if (initialSession) setSelected(initialSession);},[initialSession]);
  const current = detail?.id === activeId ? detail : undefined;
  const hasInput = Boolean(current?.session?.sources.some(source => validMapRef(source.input_map)));
  useEffect(() => {
    if (!activeId || !hasInput) return;
    const controller = new AbortController();
    request<{maps:MapReference[]}>(api+"/maps",readCatalogue(controller.signal)).then(data => {
      if (!Array.isArray(data.maps)) throw new Error("map_catalogue");
      if (!controller.signal.aborted) setPublished({id:activeId,request,refs:data.maps.filter(validMapRef)});
    }).catch(() => {if (!controller.signal.aborted) setPublished({id:activeId,request,refs:[]});});
    return () => controller.abort();
  },[request,activeId,hasInput,history.data]);
  const publishedRefs = published && published.id === activeId && published.request === request ? published.refs : [];
  const selectedScope = allRooms ? "all" : "room";
  return <section className={roomStyles.sourceTable} data-scan-catalogue>
    <h3>{t("catalogueSessionHistory")} ({groups.size})</h3>
    <p>{t("catalogueSessionHelp")}</p>
    <div className={styles.scanActions}>
      <label>{labels.scope} <select aria-label={labels.scope} value={selectedScope} onChange={event=>setAllRooms(event.target.value==="all")}><option value="room">{labels.room}</option><option value="all">{labels.all}</option></select></label>
      <label>{labels.source} <select aria-label={labels.source} value={sourceFilter} onChange={event=>setSource(event.target.value)}><option value="">{labels.all}</option>{Object.entries(sources).map(([id,label])=><option key={id} value={id}>{t(label)}</option>)}</select></label>
      <label>{labels.layer} <select aria-label={labels.layer} value={modalityFilter} onChange={event=>setModality(event.target.value)}><option value="">{labels.all}</option>{Object.entries(modalities).map(([id,label])=><option key={id} value={id}>{t(label)}</option>)}</select></label>
      <label>{labels.status} <select aria-label={labels.status} value={statusFilter} onChange={event=>setStatus(event.target.value)}><option value="">{labels.all}</option>{["committed","uploading","waiting","cancelled","finished","open","finalizing"].map(status=><option key={status} value={status}>{catalogueStatus(status,t,lang)}</option>)}</select></label>
      <label>{labels.usage} <select aria-label={labels.usage} value={usageFilter} onChange={event=>setUsage(event.target.value)}><option value="">{labels.all}</option>{(["used","unused","unknown"] as const).map(value=><option key={value} value={value}>{labels[value]}</option>)}</select></label>
      <label>{labels.from} <input type="date" value={from} onChange={event=>setFrom(event.target.value)}/></label>
      <label>{labels.to} <input type="date" value={to} onChange={event=>setTo(event.target.value)}/></label>
      <CatalogueSortField t={t} value={sort} onChange={setSort}/>
      <button onClick={history.reload}>{t("scanRefresh")}</button>
    </div>
    <small>{labels.useNote}</small>
    <div className={styles.scanActions}>
      {context && <span>{labels.profile}: {context.camera_profiles?.length ?? 0} · {t("catalogueMapHistory")}: {context.source_refs?.length ?? 0}</span>}
    </div>
    {!history.enabled && <p>{labels.noRoom}</p>}
    {history.enabled && !history.data && !history.error && <p role="status">{t("loading")}</p>}
    {history.error && <p role="alert">{t("scanReadError")}</p>}
    {history.data && !groups.size && <p>{t("scanEmpty")}</p>}
    {[...groups].map(([id,members])=><section className={styles.scanSource} key={id}>
      <strong>{history.data?.sessions.find(item=>item.session_id===id)?.label ?? members[0].label} · {labels.series} {id.slice(0,8)}</strong>
      <small>{t("scanCoverageAttempts")}: {members.length}</small>
      {members.map(item=>{
        const attempt=attempts.get(item.session_id);
        return <Fragment key={item.session_id}><div className={roomStyles.sourceRow} data-scan-attempt-row={item.session_id}>
          <div><strong>{t("catalogueCapture")} · {dateLabel(captureMs(attempt),t,lang)}</strong>
            <div>{t("catalogueCreated")}: {dateLabel(item.created_ms,t,lang)} · {locationName(item.building_id,item.level_id,item.room_id) || "—"}</div>
            <small>{item.sources.map(source=>t(sources[source.source])+" · "+catalogueStatus(source.status,t,lang)).join(" / ")} · {catalogueStatus(attempt?.transfer_status ?? item.status,t,lang)} · {labels[usage(item,attempt) as "used"|"unused"|"unknown"]}</small>
            {attempt && <div><small>{t("catalogueVerifiedSamples")} · RGB {attempt.modality_counts?.rgb?.verified ?? "—"} · Depth {attempt.modality_counts?.depth?.verified ?? "—"} · {t("scanModalityTrajectory")} {attempt.trajectory_samples ?? "—"} · {bytesLabel(attempt.bytes_received)}</small></div>}
          </div>
          <button aria-pressed={activeId===item.session_id} onClick={()=>{setSelected(item.session_id);setGeometry("");}}>{t("catalogueCapturedData")}</button>
        </div>
        {activeId===item.session_id && <section className={styles.scanSource} data-catalogue-capture={item.session_id}>
          <div className={styles.scanActions}><strong>{t("catalogueCapturedData")}</strong><button onClick={()=>onOpenSession(item.session_id,catalogueRoom(item))}>{t("catalogueOpenSession")}</button></div>
          <small>{t("scanSessionId")}: {item.session_id} · {labels.finished}: {dateLabel(attempt?.finished_at ? Date.parse(attempt.finished_at) : undefined,t,lang)}</small>
          {attempt?.capture_id && <details><summary>{attempt.capture_id}</summary><small>SHA-256: {attempt.manifest_sha256 ?? "—"}</small></details>}
          {!current && <p role="status">{t("loading")}</p>}
          {current?.failed && <p role="alert">{t("scanReadError")}</p>}
          {current?.session?.sources.map(source=><section key={source.source} className={styles.scanSource}>
            <strong>{t(sources[source.source])} · {catalogueStatus(source.status,t,lang)}</strong>
            <small>{t("scanInputLayers")}: {source.layer_count ?? "—"} · {t("scanPoints")}: {source.point_count ?? "—"}</small>
            {source.bundle?.status==="committed" && validBundle(source.bundle) && <RawArtifacts key={source.bundle.capture_id} bundle={source.bundle} sessionId={item.session_id} t={t} expanded/>}
            {validMapRef(source.map) && source.status==="ready" && renderPreview && <>
              <button aria-expanded={geometry===source.source} onClick={()=>setGeometry(value=>value===source.source?"":source.source)}>{t(geometry===source.source?"catalogueHideGeometry":"cataloguePreviewGeometry")}</button>
              {geometry===source.source && renderPreview(sessionPath(item.session_id)+"/preview?source="+source.source,source.map)}
            </>}
            {validMapRef(source.map) && source.status==="published" && <button onClick={()=>source.map && onOpenMap(source.map,catalogueRoom(item))}>{t("scanOpenMap")}</button>}
            {validMapRef(source.input_map) && (publishedRefs.some(ref => mapEqual(ref,source.input_map))
              ? <button onClick={()=>source.input_map && onOpenMap(source.input_map,catalogueRoom(item))}>{t("scanOpenMap")} · {source.input_map.revision}</button>
              : <small data-input-map-provenance>{labels.source}: {source.input_map.map_id} · {source.input_map.revision} · SHA-256 {source.input_map.sha256}</small>)}
            {validMapRef(source.map) && <details><summary>{source.map.map_id} · {source.map.revision}</summary><small>SHA-256: {source.map.sha256}</small></details>}
            {source.error && <small role="status">{source.error}</small>}
          </section>)}
        </section>}</Fragment>;
      })}
    </section>)}
  </section>;
}
