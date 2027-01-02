import { useEffect, useMemo, useRef, useState } from "react";
import { type Language, type Translate } from "./messages";
import { OrbitPreview, type EditorMarker } from "./spatial-orbit";
import { frameAxes, type Point3 } from "./spatial-geometry";
import { type MapRecord, type Summary } from "./spatial-maps";
import { boxEdges,geometryPoints,mapRef,refKey,sameMap,endpoint,objectUrl,readOptions,type Geometry,type ObjectObservation,type ObjectProposal,type ObjectRecord,type ObjectSuggestion,type ObjectSuggestionPage } from "./spatial-objects-contract";
import { useObjectEditor,type Draft,type ObjectProps } from "./spatial-objects-state";
import styles from "./vision.module.css";
import { LocationFields } from "./spatial-locations";
import { ObjectCardLink } from "./object-presentation";
import { ObjectMemory } from "./object-memory";

function markerFor(id:string,label:string,geometry:Geometry,map:MapRecord,selected=false):EditorMarker|null {
  const layer=geometry.kind==="mesh_reference"?map.document.layers.find(layer=>layer.layer_id===geometry.layer_id):undefined;
  const vertices=layer&&layer.kind!=="grid"?layer.vertices:geometryPoints(geometry);
  if(!vertices.length)return null;
  if(geometry.kind==="mesh_reference")return {id,label,points:[vertices[0]],selected};
  return {id,label,points:vertices,selected,closed:geometry.kind==="polygon",edges:geometry.kind==="oriented_box"?boxEdges(geometry):undefined};
}

function VectorFields({label,value,onChange,axes,positive=false}:Readonly<{
  label:string;value:Point3;onChange:(point:Point3)=>void;axes:string[];positive?:boolean;
}>) {
  return <fieldset className={styles.objectVector}><legend>{label}</legend>
    {axes.map((axis,i)=><label key={i}>{axis}<input type="number" step="any" min={positive?0.000001:undefined}
      aria-label={label+" "+axis} value={value[i]} onChange={event=>{
        const next=[...value] as Point3;
        const numeric=event.currentTarget.valueAsNumber;
        if(Number.isFinite(numeric)&&(!positive||numeric>0)){next[i]=numeric;onChange(next);}
      }}/></label>)}
  </fieldset>;
}

function ObjectSuggestionReview({observation,active,rows,request,t}:Readonly<{
  observation:ObjectObservation; active:ObjectRecord; rows:ObjectRecord[]; request:ObjectProps["request"]; t:Translate;
}>) {
  const [page,setPage]=useState<{candidates:ObjectSuggestion[];cursor:string|null}>();
  const [dismissed,setDismissed]=useState<ReadonlySet<string>>(new Set());
  const [busy,setBusy]=useState(false);
  const [failed,setFailed]=useState(false);
  const pendingRequest=useRef<AbortController|null>(null);
  useEffect(()=>()=>pendingRequest.current?.abort(),[]);
  async function load(cursor?:string) {
    pendingRequest.current?.abort();
    const abort=new AbortController();
    pendingRequest.current=abort;
    setBusy(true);setFailed(false);
    if(!cursor)setPage(undefined);
    const observation_id=observation.observation_id;
    try{
      const data=await request<ObjectSuggestionPage>(endpoint+"/suggestions?"+new URLSearchParams({observation_id,decision_id:observation.decision_id,...(cursor?{cursor}:{})}),readOptions(abort.signal));
      if(abort.signal.aborted)return;
      if(data.observation_id!==observation_id||data.decision_id!==observation.decision_id||data.catalog_revision!==observation.catalog_revision)throw Error("observation");
      const known=new Map(rows.map(row=>[row.object_id,row]));
      known.set(active.object_id,active);
      const candidates=new Map((cursor?page?.candidates??[]:[]).map(item=>[item.object_id,item]));
      for(const item of data.candidates){
        let record=known.get(item.object_id);
        const previous=candidates.get(item.object_id);
        if(record&&(record.state!=="active"||record.revision!==item.revision)){
          record=await request<ObjectRecord>(objectUrl(item.object_id),readOptions(abort.signal));
          if(abort.signal.aborted)return;
          if(record.object_id!==item.object_id)throw Error("catalog_identity");
        }
        if((record&&(record.state!=="active"||record.revision!==item.revision))||
            (previous&&previous.revision!==item.revision))throw Error("catalog_revision");
        candidates.set(item.object_id,item);
      }
      setPage({candidates:[...candidates.values()],cursor:data.next_cursor});
    }catch{if(!abort.signal.aborted){setPage(undefined);setFailed(true);}}
    finally{if(!abort.signal.aborted){setBusy(false);pendingRequest.current=null;}}
  }
  const visible=page?.candidates.filter(item=>!dismissed.has(item.object_id));
  return <section data-object-suggestion-review aria-label={t("objectSuggestionReview")}>
    <p>{t("objectSuggestionReview")}</p>
    <p>{t("objectSuggestionsHelp")}</p>
    <p style={{overflowWrap:"anywhere"}}>{t("objectSuggestionConfirmation")} · {observation.evidence.frame_ref.source_id}
      {" · #"}{observation.evidence.frame_ref.sequence} · {t("objectSuggestionDecision")} {observation.decision_id}
      {" · "}{t("objectSuggestionConfirmedRevision")} r{observation.catalog_revision} · {t("objectSuggestionCurrentRevision")} r{active.revision}</p>
    <button disabled={busy} onClick={()=>void load()}>{t("objectSuggestions")}</button>
    {failed&&<p role="alert">{t("objectSuggestionUnavailable")}</p>}
    {visible&&<>
      {visible.length?<ul>{visible.map(item=><li key={item.object_id} data-suggestion-object={item.object_id}>
        <ObjectCardLink id={item.object_id}>{item.display_name}</ObjectCardLink> · r{item.revision} · {t(item.category==="compatible"?"objectCompatible":item.category==="conflict"?"objectIncompatible":"objectUnknown")}
        <button aria-label={`${t("objectSuggestionDismiss")} ${item.display_name}`} onClick={()=>setDismissed(previous=>new Set([...previous,item.object_id]))}>{t("objectSuggestionDismiss")}</button>
      </li>)}</ul>:<p role="status">{t("objectSuggestionEmpty")}</p>}
      {page?.cursor&&<button disabled={busy} onClick={()=>void load(page.cursor!)}>{t("objectMore")}</button>}
    </>}
  </section>;
}

export function SpatialObjects(props:Readonly<ObjectProps&{lang:Language; preliminaryMaps?: Summary[]}>) {
  const {maps,lang,t,onCamera,preliminaryMaps=[]}=props;
  const [category,setCategory]=useState("");
  const [room,setRoom]=useState(props.initialRoom??"");
  const [showArchived,setShowArchived]=useState(false);
  const editor=useObjectEditor(props,{category,room,showArchived});
  const {mapSelection,mapSummary,currentMap,mapFailed,categories,rows,sidebarRows,cursor,catalogState,categoryState,active,activeId,draft,dirty,importReceipt,
    undo,redo,history,historyCursor,historyMarker,setHistoryMarker,historyState,observations,observationState,detailReload,mode,hits,selectedHit,pending,error,pickMiss,
    retryCatalog,retryCategories,retryMap,retryDetails,
    placement,geometry,geometryOnMap,mapRefValue,canSave,proposals,proposalCursor,edit,undoLocal,redoLocal,mayDiscard,restoreDraft,
    open,chooseMap,updatePlacement,changeTool,cancelPick,useHit,pick,save,reloadRecord,recordAction,moreObjects,moreHistory,importProposals,moreProposals,decideProposal,revokeObservation,exportCatalog,importCatalog}=editor;
  const [view3D,setView3D]=useState(false);
  const [search,setSearch]=useState("");
  const [scope,setScope]=useState(false);
  const [reason,setReason]=useState("");
  const [heading,setHeading]=useState("0");
  const [mergeId,setMergeId]=useState("");
  const [splitName,setSplitName]=useState("");
  const [selectedProposal,setSelectedProposal]=useState<ObjectProposal>();
  const [proposalName,setProposalName]=useState("");
  const [proposalCategory,setProposalCategory]=useState("");
  const [annotations,setAnnotations]=useState<File>();
  const nameInput=useRef<HTMLInputElement>(null);
  const categoryLabel=(id:string)=>categories.find(value=>value.category_id===id)?.labels[lang]??id;
  const visibleRows=sidebarRows.filter(row=>(showArchived||row.state==="active")&&(!category||row.category_id===category)&&(!room||row.room_id===room)&&
    (!scope||!mapSummary||row.current_placement?.map.map_id===mapSummary.map_id||(mapSummary.room&&row.room_id===mapSummary.room))&&
    (!search||[row.display_name,row.display_id,categoryLabel(row.category_id),...row.aliases].join(" ").toLowerCase().includes(search.toLowerCase())));
  const doc=currentMap?.document;
  function openObject(record?:ObjectRecord){
    if(open(record)){setSelectedProposal(undefined);setReason("");setMergeId("");setSplitName("");nameInput.current?.focus();}
  }
  const markers=useMemo(()=>{
    if(!currentMap)return [];
    const ref=mapRef({...currentMap.document,sha256:currentMap.sha256});
    const result=rows.flatMap(row=>{
      if(row.state!=="active"||row.object_id===activeId||!row.current_placement||!sameMap(row.current_placement.map,ref))return [];
      const marker=markerFor(row.object_id,row.display_name,row.current_placement.geometry,currentMap);
      return marker?[marker]:[];
    });
    if(placement&&sameMap(placement.map,ref)){
      const marker=markerFor(activeId??"draft",draft.display_name,placement.geometry,currentMap,true);
      if(marker)result.push(marker);
    }
    if(historyMarker&&sameMap(historyMarker.map,ref)){
      const marker=markerFor("history",t("objectMarker"),historyMarker.geometry,currentMap);
      if(marker)result.push(marker);
    }
    if(selectedProposal&&sameMap(selectedProposal.map,ref)){
      const marker=markerFor("proposal",selectedProposal.raw_label,selectedProposal.geometry,currentMap,true);
      if(marker)result.push(marker);
    }
    return result;
  },[currentMap,rows,activeId,placement,draft.display_name,historyMarker,selectedProposal,t]);
  const latestDecisions=observations.filter((row,index)=>row.object_id===activeId&&observations.findIndex(item=>item.observation_id===row.observation_id)===index&&row.is_current!==false);
  const lastObservation=latestDecisions.find(row=>row.association_status==="confirmed");
  const observationSource=lastObservation?.evidence.frame_ref.source_id;
  const listedActive=rows.find(row=>row.object_id===activeId);
  const suggestionContext=active?.state==="active"&&observationState==="ready"&&lastObservation&&!pending&&
    (!listedActive||(listedActive.revision===active.revision&&listedActive.state==="active"));
  const suggestionKey=JSON.stringify([activeId,active?.revision,
    latestDecisions.map(row=>[row.observation_id,row.decision_id,row.catalog_revision,row.association_status]),
    rows.map(row=>[row.object_id,row.revision,row.state])]);
  const labels={point:"objectPoint",polygon:"objectPolygon",oriented_box:"objectBox",mesh_reference:"objectSurface",unknown:"objectUnknownPosition"} as const;
  const onlyGrid=Boolean(doc?.layers.every(layer=>layer.kind==="grid"));
  const fixCell=(point:Point3):Point3=>placement?.unit==="cell"?[point[0],point[1],0]:point;
  return <section className={styles.objectWorkspace} data-object-workspace onKeyDown={event=>{
    if(event.key==="Escape")cancelPick();
    if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="z"&&!(event.target instanceof HTMLInputElement)){
      event.preventDefault();if(event.shiftKey)redoLocal();else undoLocal();
    }
  }}>
    <div className={styles.scanActions}>
      <label>{t("mapIdentifier")} <select value={mapSelection} disabled={pending} onChange={event=>{
        if(chooseMap(event.target.value))setSelectedProposal(undefined);
      }}>
        <option value="">{t("objectNoMap")}</option>
        {maps.map(item=><option key={refKey(item)} value={refKey(item)}>{item.room?item.room+" · ":""}{item.map_id} / {item.revision}
          {preliminaryMaps.some(reference=>sameMap(reference,item))?" · "+t("mapPreliminaryAccepted"):""}</option>)}
      </select></label>
      {doc && mapSummary && preliminaryMaps.some(reference => sameMap(reference, mapSummary))
        ? <span className={styles.mapAccepted}>{t("mapPreliminaryAccepted")}</span>
        : doc && <span>{t(doc.status==="validated"?"mapValidated":doc.status==="invalid"?"mapInvalid":"mapPending")}</span>}
      <button onClick={undoLocal} disabled={pending||!undo.length}>{t("objectUndo")}</button>
      <button onClick={redoLocal} disabled={pending||!redo.length}>{t("objectRedo")}</button>
      <button onClick={save} disabled={pending||!canSave||(!dirty&&Boolean(active))}>{t("objectSave")}</button>
      <button onClick={restoreDraft} disabled={pending||!dirty}>{t("objectDiscard")}</button>
      <button onClick={exportCatalog} disabled={pending}>{t("objectExportCatalog")}</button>
      <label>{t("objectImportCatalog")} <input type="file" accept=".json,application/json" disabled={pending||dirty} onChange={event=>{
        const file=event.target.files?.[0];event.target.value="";if(file&&window.confirm(t("objectImportConfirm")))importCatalog(file);
      }}/></label>
    </div>
    {error&&<div role={["saved","exported","imported"].includes(error)?"status":"alert"} className={["saved","exported","imported"].includes(error)?undefined:styles.alert}>
      {t({saved:"objectSaved",conflict:"objectConflict",failed:"objectError",exported:"objectCatalogExported",imported:"objectCatalogImported",snapshot_conflict:"objectCatalogConflict",snapshot_failed:"objectCatalogExchangeFailed"}[error] as Parameters<Translate>[0])}
      {error==="imported"&&importReceipt&&<span> {t("objectCatalog")} ({importReceipt.objects}) · {t("objectHistory")} ({importReceipt.events}) · {t("objectProposals")} ({importReceipt.proposals})</span>}
      {error==="conflict"&&active&&<button disabled={pending} onClick={reloadRecord}>{t("objectReload")}</button>}
    </div>}
    {categoryState==="failed"&&<p role="alert">{t("objectCategoriesUnavailable")} <button disabled={pending} onClick={retryCategories}>{t("retry")}</button></p>}
    <div className={styles.objectColumns}>
      <aside className={styles.objectSidebar}>
        <button onClick={()=>openObject()} disabled={pending}>{t("objectNew")}</button>
        <label>{t("objectSearch")} <input type="search" value={search} onChange={event=>setSearch(event.target.value)}/></label>
        <label>{t("objectCategory")} <select value={category} disabled={pending} onChange={event=>setCategory(event.target.value)}>
          <option value="">{t("objectAll")}</option>{categories.map(value=><option key={value.category_id} value={value.category_id}>{value.labels[lang]}</option>)}
        </select></label>
        {!props.workspaceRoom && <label>{t("objectRoom")} <select value={room} disabled={pending} onChange={event=>setRoom(event.target.value)}>
          <option value="">{t("objectAll")}</option>{[...new Set([...(room?[room]:[]),...maps.flatMap(item=>item.room?[item.room]:[]),...rows.flatMap(row=>row.room_id?[row.room_id]:[])])].map(id=><option key={id}>{id}</option>)}
        </select></label>}
        <label><input type="checkbox" checked={scope} disabled={!mapSummary} onChange={event=>setScope(event.target.checked)}/>{t("objectMapRoomScope")}</label>
        <label><input type="checkbox" checked={showArchived} disabled={pending} onChange={event=>setShowArchived(event.target.checked)}/>{t("objectArchived")}</label>
        <ul className={styles.objectList}>{visibleRows.map(row=><li key={row.object_id}><button data-catalog-object={row.object_id} aria-pressed={row.object_id===activeId} disabled={pending} onClick={()=>openObject(row)}>
          <strong>{row.display_name}</strong><small>{categoryLabel(row.category_id)} · {row.display_id}</small>
        </button></li>)}</ul>
        {catalogState==="loading"&&<p role="status">{t("loading")}</p>}
        {catalogState==="failed"&&<p role="alert">{t("objectCatalogUnavailable")} <button disabled={pending} onClick={retryCatalog}>{t("retry")}</button></p>}
        {catalogState==="ready"&&!visibleRows.length&&<p>{t(cursor?"objectListPageEmpty":"objectListEmpty")}</p>}
        {catalogState==="ready"&&cursor&&<><small>{t("objectLoadedCount")} {sidebarRows.length}</small> <button onClick={moreObjects} disabled={pending}>{t("objectMore")}</button></>}
        {currentMap&&<details><summary>{t("objectProposals")}</summary>
          <label>{t("objectAnnotations")} <input type="file" accept=".json,application/json" onChange={event=>setAnnotations(event.target.files?.[0])} disabled={pending}/></label>
          <button onClick={()=>importProposals(annotations)} disabled={pending}>{t("objectImport")}</button>
          {proposals.filter(row=>row.status==="pending"&&mapRefValue&&sameMap(row.map,mapRefValue)).map(row=><button key={row.proposal_id} disabled={pending} onClick={()=>{
            if(!mayDiscard())return;
            restoreDraft();setSelectedProposal(row);setProposalName(row.raw_label);setProposalCategory(row.category_id);
          }}>{row.raw_label} · {categoryLabel(row.category_id)}</button>)}
          {proposalCursor&&<button onClick={moreProposals} disabled={pending}>{t("objectMore")}</button>}
        </details>}
      </aside>
      <div className={styles.objectMap}>
        {currentMap&&doc?<>
          <div className={styles.scanActions}>
            <button aria-pressed={!view3D||onlyGrid} onClick={()=>setView3D(false)}>{t("mapView2D")}</button>
            <button aria-pressed={view3D&&!onlyGrid} disabled={onlyGrid} onClick={()=>setView3D(true)}>{t("mapView3D")}</button>
            {(Object.keys(labels) as Geometry["kind"][]).map(tool=><button key={tool} aria-pressed={mode===tool} disabled={pending||doc.status==="invalid"||
              (doc.frame.unit!=="m"&&tool==="oriented_box")||(doc.frame.unit==="unknown"&&tool!=="unknown")||(doc.frame.unit==="cell"&&tool==="mesh_reference")||(tool==="mesh_reference"&&!doc.layers.some(layer=>layer.kind==="mesh"&&layer.status!=="invalid"))} onClick={()=>changeTool(tool)}>{t(labels[tool])}</button>)}
          </div>
          {mode&&mode!=="unknown"&&<p>{t("objectPickSurface")}</p>}
          <OrbitPreview key={currentMap.sha256} layers={doc.layers} frame={doc.frame} t={t}
            plan={!view3D||onlyGrid} onPick={pending?undefined:pick} markers={markers}
            selection={selectedHit} onSelectMarker={!mode&&!pending?id=>{
              const record=rows.find(row=>row.object_id===id);if(record)openObject(record);
            }:undefined}/>
          {pickMiss&&<p role="status">{t("objectPickMiss")}</p>}
          {hits.length>1&&<div role="group" aria-label={t("objectPickAmbiguous")} className={styles.scanActions}>
            <p>{t("objectPickAmbiguous")}</p>{hits.map((hit,index)=><button key={index} disabled={pending} onClick={()=>useHit(hit)}>
              {hit.layerId} · {hit.point.map(value=>value.toFixed(3)).join(", ")}
            </button>)}
          </div>}
          {selectedHit&&<p>{t("objectSelected")} · {selectedHit.layerId} · {selectedHit.cell?selectedHit.cell.join(", "):selectedHit.point.map(value=>value.toFixed(3)).join(", ")}</p>}
          {doc.frame.unit==="cell"&&<p>{t("objectGridNote")}</p>}
        </>:<p role={mapFailed?"alert":undefined}>{mapFailed?t("mapReadFailed"):mapSummary?t("loading"):t("objectNoMap")}{mapFailed&&<button disabled={pending} onClick={retryMap}>{t("retry")}</button>}</p>}
      </div>
      <aside className={styles.objectSidebar}>
        {selectedProposal?<><h3>{t("objectProposals")}</h3>
          <label>{t("objectProposalName")} <input value={proposalName} maxLength={128} onChange={event=>setProposalName(event.target.value)}/></label>
          <label>{t("objectCategory")} <select value={proposalCategory} onChange={event=>setProposalCategory(event.target.value)}>
            {categories.map(value=><option key={value.category_id} value={value.category_id}>{value.labels[lang]}</option>)}</select></label>
          <button disabled={pending||!proposalName.trim()} onClick={()=>decideProposal(selectedProposal,"accept",proposalName,proposalCategory,()=>setSelectedProposal(undefined))}>{t("objectAccept")}</button>
          <button disabled={pending} onClick={()=>decideProposal(selectedProposal,"reject","","",()=>setSelectedProposal(undefined))}>{t("objectReject")}</button>
          <button onClick={()=>setSelectedProposal(undefined)}>{t("objectCancel")}</button></>:
        <>
          <h3>{active?active.display_id:t("objectNew")}</h3>
          {active?.state==="active"&&<ObjectMemory key={[active.object_id,active.revision,detailReload,JSON.stringify(latestDecisions.map(row=>row.decision_id))].join("/")}
            id={active.object_id} t={t} request={props.request}/>}
          <fieldset disabled={pending||active?.state==="merged"} className={styles.objectForm}>
            <label>{t("objectName")} <input ref={nameInput} value={draft.display_name} maxLength={128} onChange={event=>edit({...draft,display_name:event.target.value})}/></label>
            <label>{t("objectCategory")} <select value={draft.category_id} onChange={event=>edit({...draft,category_id:event.target.value})}>
              {categories.map(value=><option key={value.category_id} value={value.category_id}>{value.labels[lang]}</option>)}
            </select></label>
            <LocationFields key={activeId ?? ("new/"+mapSelection)} autoDefault={!active} disabled={pending} onDefault={editor.initializeLocation} t={t} value={{building: draft.building_id ?? "", level: draft.level_id ?? "", room: draft.room_id ?? ""}}
              onChange={value => edit({...draft, building_id: value.building || null, level_id: value.level || null, room_id: value.room || null})}/>
            <label>{t("objectAliases")} <input value={draft.aliases.join(",")} onChange={event=>edit({...draft,aliases:event.target.value.split(",")})}/></label>
            <label>{t("objectMobility")} <select value={draft.mobility} onChange={event=>edit({...draft,mobility:event.target.value as Draft["mobility"]})}>
              <option value="unknown">{t("objectUnknown")}</option><option value="fixed">{t("objectFixed")}</option><option value="movable">{t("objectMovable")}</option></select></label>
            <h4>{t("objectPosition")}</h4>
            <p>{!geometry||geometry.kind==="unknown"?t("objectUnknownPosition"):t("objectApprox")}</p>
            {currentMap&&mode==="point"&&(!geometryOnMap||geometry?.kind!=="point")&&currentMap.document.frame.unit!=="unknown"&&<button onClick={()=>updatePlacement({kind:"point",point:[0,0,0]},"manual_point")}>{t("objectEditCoordinates")}</button>}
            {geometry&&placement&&<p>{placement.map.map_id} / {placement.map.revision} · {placement.unit}</p>}
            {geometryOnMap&&geometry?.kind==="point"&&<VectorFields label={t("objectLocation")} value={geometry.point} axes={placement!.axes}
              onChange={point=>updatePlacement({kind:"point",point:fixCell(point)},"manual_point")}/>}
            {geometryOnMap&&geometry?.kind==="polygon"&&<>{geometry.vertices.map((point,index)=><VectorFields key={index} label={t("objectPoint")+" "+(index+1)} value={point} axes={placement!.axes}
              onChange={value=>updatePlacement({kind:"polygon",vertices:geometry.vertices.map((p,i)=>i===index?fixCell(value):p)},"manual_shape")}/>)}
              <button onClick={()=>updatePlacement({...geometry,vertices:geometry.vertices.slice(0,-1)},"manual_shape")}>{t("objectUndo")}</button></>}
            {geometryOnMap&&geometry?.kind==="oriented_box"&&<>
              <VectorFields label={t("objectLocation")} value={geometry.center} axes={placement!.axes} onChange={center=>updatePlacement({...geometry,center},"manual_shape")}/>
              <VectorFields label={t("objectSize")} value={geometry.size} positive axes={placement!.axes} onChange={size=>updatePlacement({...geometry,size},"manual_shape")}/>
              <p>Quaternion XYZW · {geometry.orientation.map(value=>value.toFixed(4)).join(", ")}</p>
              <label>{t("objectHeading")} <input type="number" step="any" value={heading} onChange={event=>setHeading(event.target.value)}/></label>
              <button disabled={!currentMap||!Number.isFinite(Number(heading))||!heading.trim()} onClick={()=>{
                const angle=Number(heading)*Math.PI/360;
                const orientation:[number,number,number,number]=[0,0,0,Math.cos(angle)];
                const axes=frameAxes(currentMap!.document.frame);
                orientation[axes.up]=Math.sin(angle)*axes.upSign;
                updatePlacement({...geometry,orientation},"manual_shape");
              }}>{t("objectApplyHeading")}</button></>}
            {geometry?.kind==="mesh_reference"&&<p>{t("mapLayer")} · {geometry.layer_id}</p>}
            {active&&<p>{t("objectState")} · {t(active.state==="active"?"objectActive":active.state==="merged"?"objectMerged":"objectArchived")}</p>}
          </fieldset>
          <button disabled={pending||!canSave||(!dirty&&Boolean(active))} onClick={save}>{t("objectSave")}</button>
          {active&&<>
            <h4>{t("objectObservation")}</h4>
            {lastObservation?<>
              {observationSource&&onCamera&&<button onClick={()=>{if(mayDiscard()){restoreDraft();onCamera(observationSource,lastObservation.evidence.frame_ref.device_id,active.object_id,mapRefValue);}}}>{t("objectViewCamera")}</button>}
              <button disabled={pending} onClick={()=>{if(window.confirm(t("objectRevoke")))revokeObservation(lastObservation);}}>{t("objectRevoke")}</button>
              {suggestionContext&&<ObjectSuggestionReview key={suggestionKey} observation={lastObservation} active={active} rows={rows} request={props.request} t={t}/>}
              </>:observationState==="failed"?<p role="alert">{t("objectObservationsUnavailable")} <button disabled={pending} onClick={retryDetails}>{t("retry")}</button></p>
                :<p>{t(observationState==="loading"?"loading":"objectNone")}</p>}
            {observations.length>0&&<details>
              <summary>{t("objectObservationHistory")}</summary>
              {observations.length===100&&<small>{t("objectObservationHistoryLimit")}</small>}
              <ul className={styles.objectList}>{observations.map(row=>{
                const context=row.room_context;
                const room=row.observed_room;
                return <li key={row.decision_id} style={{overflowWrap:"anywhere"}}>
                  {row.evidence.frame_ref.source_id} · #{row.evidence.frame_ref.sequence} · {new Date(row.created_ms).toLocaleString(lang)} · r{row.catalog_revision} · {t(row.association_status==="confirmed"?"objectConfirmed":"objectRevoked")}
                  {row.is_current===false&&" · "+t("objectDecisionSuperseded")}
                  {room&&<div>{t("memoryObservedRoom")} {context?.name} ({room.building_id}/{room.level_id}/{room.room_id})</div>}
                  {context&&<details>
                    <summary>{t("observationMaps")} · r{context.snapshot.revision} ({context.snapshot.bindings.length})</summary>
                    {context.snapshot.bindings.map(binding=><div key={JSON.stringify(binding)}>
                      {binding.map.map_id} · {binding.map.revision} · {binding.map.sha256.slice(0,12)}
                      {binding.zone_layer_id&&" · "+binding.zone_layer_id}{binding.zone_id&&" / "+binding.zone_id}
                      {" · "}{t(binding.binding_state==="unchanged"?"mapUnchanged":binding.binding_state==="historical"?"mapHistorical":"mapUnknown")}
                    </div>)}
                  </details>}
                </li>;
              })}</ul>
            </details>}
            <details><summary>{t("objectHistory")}</summary>
              {historyState==="failed"&&<p role="alert">{t("objectHistoryUnavailable")} <button disabled={pending} onClick={retryDetails}>{t("retry")}</button></p>}
              {historyState==="loading"&&<p role="status">{t("loading")}</p>}
              <label>{t("objectReason")} <input value={reason} maxLength={512} onChange={event=>setReason(event.target.value)}/></label>
              <ol className={styles.objectList}>{history.map(event=><li key={event.revision}>
                <span>#{event.revision} · {event.action} · {event.object.display_name}</span>
                <small>{new Date(event.created_ms).toLocaleString(lang)}{event.reason&&" · "+event.reason}</small>
                {event.object.current_placement&&<button onClick={()=>setHistoryMarker(event.object.current_placement)}>{t("objectMarker")}</button>}
                <button disabled={pending||dirty||!reason.trim()||event.revision===active.revision} onClick={()=>recordAction("/revert",{target_revision:event.revision},reason)}>{t("objectRevert")}</button>
              </li>)}</ol>
              {historyCursor&&<button onClick={moreHistory} disabled={pending}>{t("objectMore")}</button>}
              <button disabled={pending||dirty||!reason.trim()||active.state==="merged"} onClick={()=>recordAction("",{state:active.state==="active"?"archived":"active"},reason,"PATCH")}>{t(active.state==="active"?"objectArchive":"objectRestore")}</button>
              <label>{t("objectMerge")} <select value={mergeId} onChange={event=>setMergeId(event.target.value)}>
                <option value="">{t("objectNone")}</option>{rows.filter(row=>row.object_id!==activeId&&row.state==="active").map(row=><option key={row.object_id} value={row.object_id}>{row.display_name} · {row.display_id}</option>)}</select></label>
              <button disabled={pending||dirty||!reason.trim()||!mergeId||active.state!=="active"} onClick={()=>recordAction("/merge",{source_object_id:mergeId,source_expected_revision:rows.find(row=>row.object_id===mergeId)?.revision},reason)}>{t("objectMerge")}</button>
              <label>{t("objectSplit")} <input value={splitName} maxLength={128} onChange={event=>setSplitName(event.target.value)}/></label>
              <button disabled={pending||dirty||!reason.trim()||!splitName.trim()||active.state!=="active"} onClick={()=>recordAction("/split",{display_name:splitName.trim()},reason)}>{t("objectSplit")}</button>
            </details>
          </>}
        </>}
      </aside>
    </div>
  </section>;
}
