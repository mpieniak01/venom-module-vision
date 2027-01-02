import {useLocationNames} from "./spatial-locations";
import {useEffect,useRef,useState} from "react";
import {catalogueText,catalogueRoom,type CatalogueProps,activeResult,currentActiveResult,useCatalogueHistory,type HistoryResult,dateLabel,bytesLabel,CatalogueSortField,type CatalogueSort,resultPath,resultBase,validMapRef,mapEqual,reconstructionStatus} from "./spatial-catalogue";
import {notifyVisualVariantChanged,useVisualVariantInvalidation} from "./spatial-model-status";
import {api} from "./stream";
import {roomQuery,type MapReference} from "./room-context";
import {TexturedRoomModel} from "./spatial-textured-model";
import styles from "./vision.module.css";
import roomStyles from "./spatial-workspace.module.css";

type VisualSelection = {operation_id:string; group_id:string; result_id:string; group_sha256:string; map_ref:MapReference; glb_sha256:string};
type VisualVariant = {schema_version:1; status:"baseline"|"selected"|"unavailable"; selection:VisualSelection|null};
type ResultSelection = {result_id:string; operation_id:string};
const sameResult = (result:ResultSelection, selection:ResultSelection | undefined) => selection?.result_id === result.result_id && selection.operation_id === result.operation_id;
const variants = {
  pl:{selected:"Wybrany wariant wizualny",choose:"Ustaw jako wariant wizualny",restore:"Przywróć bazowy wariant wizualny",help:"Wariant wizualny dotyczy tekstur; model używany do nawigacji pozostaje bazowy.",error:"Nie udało się potwierdzić zgodności wariantu wizualnego."},
  en:{selected:"Selected visual variant",choose:"Select visual variant",restore:"Restore baseline visual variant",help:"The visual variant applies to textures. Navigation uses the baseline model.",error:"Visual variant compatibility could not be verified."},
  de:{selected:"Ausgewählte visuelle Variante",choose:"Visuelle Variante auswählen",restore:"Visuelle Basisvariante wiederherstellen",help:"Die visuelle Variante betrifft Texturen. Die Navigation verwendet das Basismodell.",error:"Kompatibilität der visuellen Variante konnte nicht bestätigt werden."}
} as const;

export function ReconstructionHistory({request,t,lang,room,context,onOpenSession,onOpenMap,renderPreview,initialSession,onVisualVariantChanged}: Readonly<CatalogueProps & {onVisualVariantChanged?:()=>void}>) {
  const labels=catalogueText[lang];
  const locationName = useLocationNames();
  const variantLabels=variants[lang];
  const [variant,setVariant]=useState<{path:string; value:VisualVariant}>();
  const [variantError,setVariantError]=useState(false);
  const [variantBusy,setVariantBusy]=useState(false);
  const variantCommand=useRef<AbortController|null>(null);
  const roomKey=roomQuery(room).toString();
  const variantPath=room.building && room.level && room.room ? api+"/rooms/visual-variant?"+roomKey : "";
  const variantInvalidation=useVisualVariantInvalidation(variantPath ? roomKey : "");
  const currentVariant=variant?.path===variantPath ? variant.value : undefined;
  const baseline=context?.reference_layout?.quest_supplement;
  const [sort,setSort]=useState<CatalogueSort>("newest");
  const [allRooms,setAllRooms]=useState(false);
  const [scope,setScope]=useState("");
  const [status,setStatus]=useState("");
  const pageKey=allRooms && !scope ? "all" : roomKey;
  const [pagination,setPagination]=useState({key:pageKey,offset:0});
  const offset=pagination.key===pageKey ? pagination.offset : 0;
  const setOffset=(value:number)=>setPagination({key:pageKey,offset:value});
  const [selection,setSelection]=useState<ResultSelection & {roomKey:string}>();
  const exactSelection=selection?.roomKey===roomKey ? selection : undefined;
  const selectResult=(result:ResultSelection)=>setSelection({roomKey,result_id:result.result_id,operation_id:result.operation_id});
  const [preview,setPreview]=useState<"model"|"geometry">();
  const [busy,setBusy]=useState(false);
  const [failure,setFailure]=useState(false);
  const command=useRef<AbortController|null>(null);
  const history=useCatalogueHistory(request,room,allRooms,context?.context_revision,offset,{context,sort,status,usage:scope});
  const results=history.data?.results ?? [];
  const active=currentActiveResult(history.data,context);
  const visible=results;
  const explicit=exactSelection && visible.find(result=>sameResult(result,exactSelection));
  const direct=useCatalogueHistory(request,room,allRooms,context?.context_revision,0,{context,
    result_id:exactSelection?.result_id,operation_id:exactSelection?.operation_id,enabled:Boolean(exactSelection && !explicit)});
  const selected=exactSelection ? explicit ?? direct.data?.results.find(result=>sameResult(result,exactSelection)) :
    visible.find(result=>initialSession && (result.session_id===initialSession || result.operation_id===initialSession)) ?? visible.find(result=>activeResult(result,context)) ?? visible[0];
  const sessionLabels=new Map((history.data?.sessions ?? []).map(session=>[session.session_id,session.label]));
  const digestCounts=new Map<string,number>();
  for (const result of results) for (const digest of new Set(result.artifacts.filter(item=>item.available && item.kind==="glb").map(item=>item.sha256))) digestCounts.set(digest,(digestCounts.get(digest) ?? 0)+1);
  useEffect(()=>{
    setBusy(false);setFailure(false);setPreview(undefined);
    return ()=>{command.current?.abort();variantCommand.current?.abort();};
  },[request,roomKey]);
  useEffect(()=>{
    setVariantError(false);
    if (!variantPath || !baseline?.group_model) return;
    const controller=new AbortController();
    request<VisualVariant>(variantPath,{signal:controller.signal,cache:"no-store",redirect:"error"}).then(value=>{
      if (value.schema_version!==1 || !["baseline","selected","unavailable"].includes(value.status)) throw new Error("variant");
      if (!controller.signal.aborted) {setVariant({path:variantPath,value});setVariantError(false);}
    }).catch(()=>{if (!controller.signal.aborted) setVariantError(true);});
    return ()=>controller.abort();
  },[request,variantPath,baseline?.group_model?.result_id,context?.context_revision,variantInvalidation.epoch]);
  useEffect(()=>setVariantBusy(false),[request,roomKey]);
  function eligibleVariant(result:HistoryResult):VisualSelection|undefined {
    if (!baseline?.group_model || !currentVariant || currentVariant.status==="unavailable" ||
        result.operation_id!==baseline.operation_id || result.group_id!==baseline.group_model.group_id || result.group_sha256!==baseline.group_model.group_sha256 ||
        result.room.building_id!==room.building || result.room.level_id!==room.level || result.room.room_id!==room.room ||
        !mapEqual(result.map_ref,baseline.group_model.map_ref)) return;
    const glb=result.artifacts.find(item=>item.kind==="glb" && item.available);
    if (!glb || !result.group_id || !result.group_sha256 || !validMapRef(result.map_ref)) return;
    return {operation_id:result.operation_id,group_id:result.group_id,result_id:result.result_id,group_sha256:result.group_sha256,map_ref:result.map_ref,glb_sha256:glb.sha256};
  }
  async function changeVariant(selection:VisualSelection|null) {
    if (variantBusy) return;
    const controller=new AbortController();
    variantCommand.current=controller;setVariantBusy(true);setVariantError(false);
    try {
      const value=await request<VisualVariant>(variantPath,{method:"PUT",body:JSON.stringify({selection}),headers:{"Content-Type":"application/json"},signal:controller.signal,redirect:"error"});
      if (value.schema_version!==1 || value.status!==(selection?"selected":"baseline")) throw new Error("variant");
      if (!controller.signal.aborted) {setVariant({path:variantPath,value});notifyVisualVariantChanged(roomKey);onVisualVariantChanged?.();}
    } catch {if (!controller.signal.aborted) setVariantError(true);}
    finally {if (!controller.signal.aborted) setVariantBusy(false);}
  }
  const eligibleSelected=selected && eligibleVariant(selected);
  useEffect(()=>{setPagination(current=>current.key===pageKey ? current : {key:pageKey,offset:0});},[pageKey]);
  useEffect(()=>{
    if (history.data && offset>0 && offset>=history.data.total) setPagination({key:pageKey,offset:0});
  },[history.data,offset,pageKey]);
  useEffect(()=>{setPreview(undefined);setFailure(false);},[selected?.result_id,selected?.operation_id]);
  async function rebuild(result:HistoryResult) {
    if (busy) return;
    const controller=new AbortController();
    command.current=controller;
    setBusy(true);setFailure(false);
    try {
      const updated=await request<{result_id?:string}>(resultBase(result)+"/build",{method:"POST",body:"{}",headers:{"Content-Type":"application/json"},signal:controller.signal,redirect:"error"});
      if (!controller.signal.aborted) {
        if (updated.result_id) selectResult({result_id:updated.result_id,operation_id:result.operation_id});
        history.reload();direct.reload();
      }
    } catch {if (!controller.signal.aborted) setFailure(true);}
    finally {if (!controller.signal.aborted) setBusy(false);}
  }
  function returnActive() {
    setScope("");setStatus("");setOffset(0);setPreview(undefined);
    if (active) selectResult(active);
    else if (baseline?.group_model) selectResult({result_id:baseline.group_model.result_id,operation_id:baseline.operation_id});
  }
  function resetResults() {setOffset(0);setSelection(undefined);setPreview(undefined);}
  function refreshResults() {history.reload();direct.reload();variantInvalidation.reload();}
  return <section className={roomStyles.sourceTable} data-reconstruction-history>
    <h3>{labels.history} ({history.data?.total ?? 0})</h3>
    <p>{labels.modelNote}</p>
    {baseline?.group_model && currentVariant && <div className={styles.scanActions} data-visual-variant={currentVariant.status}>
      <small>{variantLabels.help}</small>
      {currentVariant.status==="selected" && <strong>{variantLabels.selected}: {currentVariant.selection?.result_id.slice(0,12)}</strong>}
      {currentVariant.status==="unavailable" && <small>{variantLabels.error}</small>}
      {currentVariant.status!=="baseline" && <button disabled={variantBusy} onClick={()=>void changeVariant(null)}>{variantLabels.restore}</button>}
    </div>}
    {variantError && <p role="status">{variantLabels.error}</p>}
    <div className={styles.scanActions}>
      <label>{labels.scope} <select aria-label={labels.scope} value={allRooms?"all":"room"} onChange={event=>{resetResults();setAllRooms(event.target.value==="all");}}><option value="room">{labels.room}</option><option value="all">{labels.all}</option></select></label>
      <label>{labels.usage} <select aria-label={labels.usage} value={scope} onChange={event=>{resetResults();setScope(event.target.value);}}><option value="">{labels.all}</option><option value="active">{labels.active}</option><option value="archive">{labels.archived}</option></select></label>
      <label>{labels.status} <select aria-label={labels.status} value={status} onChange={event=>{resetResults();setStatus(event.target.value);}}><option value="">{labels.all}</option>{[...new Set([...(history.data?.statuses ?? results.map(result=>result.status)),status])].filter(Boolean).map(value=><option key={value} value={value}>{reconstructionStatus(value,t)}</option>)}</select></label>
      <CatalogueSortField t={t} value={sort} onChange={value=>{resetResults();setSort(value);}}/>
      <button onClick={refreshResults}>{t("scanRefresh")}</button>
      {context?.reference_layout?.quest_supplement?.group_model && <button onClick={returnActive}>{labels.returnActive}</button>}
    </div>
    {!history.enabled && <p>{labels.noRoom}</p>}
    {history.enabled && !history.data && !history.error && <p role="status">{t("loading")}</p>}
    {history.error && <p role="alert">{t("scanReadError")}</p>}
    {history.data?.damaged ? <p role="status">{labels.damaged}: {history.data.damaged}</p> : null}
    {history.data && !visible.length && <p>{t("scanEmpty")}</p>}
    {visible.map(result=>{
      const glb=result.artifacts.find(item=>item.kind==="glb" && item.available);
      return <div key={result.operation_id+result.result_id} className={roomStyles.sourceRow} data-reconstruction-result={result.result_id}>
        <div><strong>{currentVariant?.selection?.result_id===result.result_id?variantLabels.selected:activeResult(result,context)?labels.active:labels.archived} · {result.result_id.slice(0,12)}</strong>
          <div>{labels.saved}: {dateLabel(result.saved_ms,t,lang)} · {sessionLabels.get(result.operation_id) ?? result.operation_id} · {locationName(result.room.building_id,result.room.level_id,result.room.room_id) || "—"}</div>
          <small>{t(glb ? "catalogueModelAvailable" : "catalogueReportOnly")} · {reconstructionStatus(result.status,t)} · {t("scanTriangles")}: {result.counts?.triangles ?? "—"}
            {result.texture?.area_fraction != null && <> · RGB {(result.texture.area_fraction*100).toFixed(1)}%</>}
            {glb && (digestCounts.get(glb.sha256) ?? 0)>1 && <> · {labels.duplicate}</>}
          </small>
        </div><button aria-pressed={sameResult(result,selected)} onClick={()=>{selectResult(result);setPreview(undefined);}}>{t("scanPreview")}</button>
      </div>;
    })}
    {history.data && history.data.total>history.data.limit && <div className={styles.scanActions}>
      <button disabled={offset===0} onClick={()=>{setSelection(undefined);setOffset(Math.max(0,offset-history.data!.limit));}}>{labels.previousPage}</button><span>{offset+1}–{Math.min(offset+history.data.limit,history.data.total)} / {history.data.total}</span>
      <button disabled={offset+history.data.limit>=history.data.total} onClick={()=>{setSelection(undefined);setOffset(offset+history.data!.limit);}}>{labels.nextPage}</button>
    </div>}
    {exactSelection && !selected && <p role={direct.error || direct.data ? "alert" : "status"}>{t(direct.error || direct.data ? "scanReadError" : "loading")}</p>}
    {selected && <section className={styles.scanSource} data-reconstruction-selected={selected.result_id}>
      <strong>{activeResult(selected,context)?labels.active:labels.archived} · {selected.result_id}</strong>
      <div className={styles.mapDetails}>
        <span>{t("scanPoints")}: <b>{selected.counts?.points ?? "—"}</b></span>
        <span>{t("scanTriangles")}: <b>{selected.counts?.triangles ?? "—"}</b></span>
        <span>{t("scanColoredPoints")}: <b>{selected.counts?.colored_vertices ?? "—"}</b></span>
        <span>{t("scanAccepted")}: <b>{selected.observations?.accepted ?? "—"}</b></span>
        <span>{t("scanRejected")}: <b>{selected.observations?.rejected ?? "—"}</b></span>
        {selected.texture?.textured_area_m2!=null && <span>RGB: <b>{selected.texture.textured_area_m2.toFixed(1)} / {selected.texture.total_area_m2?.toFixed(1) ?? "—"} m²</b></span>}
      </div>
      <details><summary>{t("mapQualification")}</summary><div>{selected.algorithm}</div><div>{[selected.qualification?.geometry,selected.qualification?.color,selected.qualification?.shared_space,selected.qualification?.navigation].filter(Boolean).join(" · ")}</div>{selected.qualification?.reasons?.map((reason,index)=><div key={index}>{reason}</div>)}</details>
      <details><summary>{labels.source} ({selected.accepted_captures.length} / {selected.rejected_captures.length})</summary>
        {[...selected.accepted_captures,...selected.rejected_captures].map(item=><div key={item.capture_id}><small>{item.capture_id} · {item.contribution ?? item.reason ?? "—"} · SHA-256 {item.manifest_sha256}</small></div>)}
        {selected.capture_id && <small>{selected.capture_id} · SHA-256 {selected.capture_sha256}</small>}
      </details>
      <div className={styles.scanActions}>
        <button onClick={()=>onOpenSession(selected.session_id,catalogueRoom(selected.room))}>{t("catalogueOpenSession")}</button>
        {selected.artifacts.some(item=>item.kind==="glb" && item.available) && <button aria-pressed={preview==="model"} onClick={()=>setPreview(value=>value==="model"?undefined:"model")}>{t("catalogueRoomModel")}</button>}
        {validMapRef(selected.map_ref) && renderPreview && <button aria-pressed={preview==="geometry"} onClick={()=>setPreview(value=>value==="geometry"?undefined:"geometry")}>{t("cataloguePreviewGeometry")}</button>}
        {validMapRef(selected.scene_map_ref) && <button onClick={()=>selected.scene_map_ref && onOpenMap(selected.scene_map_ref,catalogueRoom(selected.room))}>{t("scanOpenMap")}</button>}
        {eligibleSelected && !activeResult(selected,context) && currentVariant?.selection?.result_id!==selected.result_id && <button data-visual-variant-select={selected.result_id} disabled={variantBusy} onClick={()=>void changeVariant(eligibleSelected)}>{variantLabels.choose}</button>}
        <button disabled={busy} onClick={()=>void rebuild(selected)}>{labels.rebuild}</button>
        {busy && <span role="status">{t("scanBusy")}</span>}
      </div>
      {failure && <p role="alert">{t("scanActionError")}</p>}
      <details><summary>{t("scanArtifactDownload")} ({selected.artifacts.length})</summary>
        {selected.artifacts.map(item=><div key={item.kind}>{item.available?<a href={resultPath(selected)+"/artifacts/"+encodeURIComponent(item.kind)} download>{item.kind.toUpperCase()} · {bytesLabel(item.size_bytes)}</a>:<span>{item.kind.toUpperCase()} · {labels.missing}</span>}<small> · SHA-256 {item.sha256}</small></div>)}
      </details>
      {preview==="model" && <TexturedRoomModel key={selected.result_id} url={resultPath(selected)+"/artifacts/glb"} t={t} embedded/>}
      {preview==="geometry" && validMapRef(selected.map_ref) && renderPreview?.(resultPath(selected)+"/preview",selected.map_ref)}
    </section>}
  </section>;
}
