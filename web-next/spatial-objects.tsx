import { useMemo, useRef, useState } from "react";
import { type Language, type Translate } from "./messages";
import { OrbitPreview, type EditorMarker } from "./spatial-orbit";
import { frameAxes, type Point3 } from "./spatial-geometry";
import { type MapRecord, type Summary } from "./spatial-maps";
import { boxEdges,geometryPoints,mapRef,refKey,sameMap,endpoint,readOptions,type Geometry,type ObjectProposal,type ObjectRecord,type ObjectSuggestion } from "./spatial-objects-contract";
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

export function SpatialObjects(props:Readonly<ObjectProps&{lang:Language; preliminaryMaps?: Summary[]}>) {
  const {maps,lang,t,onCamera,preliminaryMaps=[]}=props;
  const editor=useObjectEditor(props);
  const {mapSelection,mapSummary,currentMap,mapFailed,categories,rows,cursor,active,activeId,draft,dirty,
    undo,redo,history,historyCursor,historyMarker,setHistoryMarker,observations,mode,hits,selectedHit,pending,error,pickMiss,
    placement,geometry,geometryOnMap,mapRefValue,canSave,proposals,proposalCursor,edit,undoLocal,redoLocal,mayDiscard,restoreDraft,
    open,chooseMap,updatePlacement,changeTool,cancelPick,useHit,pick,save,reloadRecord,recordAction,moreObjects,moreHistory,importProposals,moreProposals,decideProposal,revokeObservation,exportCatalog,importCatalog}=editor;
  const [view3D,setView3D]=useState(false);
  const [search,setSearch]=useState("");
  const [category,setCategory]=useState("");
  const [room,setRoom]=useState(props.initialRoom??"");
  const [scope,setScope]=useState(false);
  const [showArchived,setShowArchived]=useState(false);
  const [reason,setReason]=useState("");
  const [heading,setHeading]=useState("0");
  const [mergeId,setMergeId]=useState("");
  const [splitName,setSplitName]=useState("");
  const [selectedProposal,setSelectedProposal]=useState<ObjectProposal>();
  const [proposalName,setProposalName]=useState("");
  const [proposalCategory,setProposalCategory]=useState("");
  const [annotations,setAnnotations]=useState<File>();
  const [suggestions,setSuggestions]=useState<ObjectSuggestion[]>([]);
  const [suggestionCursor,setSuggestionCursor]=useState<string|null>(null);
  const [suggestionError,setSuggestionError]=useState(false);
  const [suggestionBusy,setSuggestionBusy]=useState(false);
  const suggestionGeneration=useRef(0);
  const nameInput=useRef<HTMLInputElement>(null);
  const categoryLabel=(id:string)=>categories.find(value=>value.category_id===id)?.labels[lang]??id;
  const visibleRows=rows.filter(row=>(showArchived||row.state==="active")&&(!category||row.category_id===category)&&(!room||row.room_id===room)&&
    (!scope||!mapSummary||row.current_placement?.map.map_id===mapSummary.map_id||(mapSummary.room&&row.room_id===mapSummary.room))&&
    (!search||[row.display_name,row.display_id,categoryLabel(row.category_id),...row.aliases].join(" ").toLowerCase().includes(search.toLowerCase())));
  const doc=currentMap?.document;
  function openObject(record?:ObjectRecord){
    if(open(record)){suggestionGeneration.current++;setSuggestionBusy(false);setSelectedProposal(undefined);setSuggestions([]);setSuggestionCursor(null);setSuggestionError(false);setReason("");setMergeId("");setSplitName("");nameInput.current?.focus();}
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
  const latestDecisions=observations.filter((row,index)=>row.object_id===activeId&&observations.findIndex(item=>item.observation_id===row.observation_id)===index);
  const lastObservation=latestDecisions.find(row=>row.association_status==="confirmed");
  const observationSource=lastObservation?.evidence.frame_ref.source_id;
  async function loadSuggestions(cursor?:string) {
    if(!lastObservation)return;
    const id=lastObservation.observation_id;
    const generation=++suggestionGeneration.current;
    setSuggestionBusy(true);setSuggestionError(false);
    try{
      const data=await props.request<{observation_id:string;candidates:ObjectSuggestion[];next_cursor:string|null}>(endpoint+"/suggestions?"+new URLSearchParams({observation_id:id,...(cursor?{cursor}:{})}),readOptions());
      if(generation!==suggestionGeneration.current)return;
      if(data.observation_id!==id)throw Error("observation");
      setSuggestions(previous=>cursor?[...previous,...data.candidates]:data.candidates);setSuggestionCursor(data.next_cursor);
    }catch{if(generation===suggestionGeneration.current)setSuggestionError(true);}finally{if(generation===suggestionGeneration.current)setSuggestionBusy(false);}
  }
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
    {error&&<div role={error==="saved"?"status":"alert"} className={error!=="saved"?styles.alert:undefined}>
      {t(error==="saved"?"objectSaved":error==="conflict"?"objectConflict":"objectError")}
      {error==="conflict"&&active&&<button disabled={pending} onClick={reloadRecord}>{t("objectReload")}</button>}
    </div>}
    <div className={styles.objectColumns}>
      <aside className={styles.objectSidebar}>
        <button onClick={()=>openObject()} disabled={pending}>{t("objectNew")}</button>
        <label>{t("objectSearch")} <input type="search" value={search} onChange={event=>setSearch(event.target.value)}/></label>
        <label>{t("objectCategory")} <select value={category} onChange={event=>setCategory(event.target.value)}>
          <option value="">{t("objectAll")}</option>{categories.map(value=><option key={value.category_id} value={value.category_id}>{value.labels[lang]}</option>)}
        </select></label>
        <label>{t("objectRoom")} <select value={room} onChange={event=>setRoom(event.target.value)}>
          <option value="">{t("objectAll")}</option>{[...new Set([...(room?[room]:[]),...rows.flatMap(row=>row.room_id?[row.room_id]:[])])].map(id=><option key={id}>{id}</option>)}
        </select></label>
        <label><input type="checkbox" checked={scope} onChange={event=>setScope(event.target.checked)}/>{t("objectMapScope")}</label>
        <label><input type="checkbox" checked={showArchived} onChange={event=>setShowArchived(event.target.checked)}/>{t("objectArchived")}</label>
        <ul className={styles.objectList}>{visibleRows.map(row=><li key={row.object_id}><button data-catalog-object={row.object_id} aria-pressed={row.object_id===activeId} disabled={pending} onClick={()=>openObject(row)}>
          <strong>{row.display_name}</strong><small>{categoryLabel(row.category_id)} · {row.display_id}</small>
        </button></li>)}</ul>
        {!visibleRows.length&&<p>{t("objectListEmpty")}</p>}
        {cursor&&<button onClick={moreObjects} disabled={pending}>{t("objectMore")}</button>}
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
        </>:<p>{mapFailed?t("mapReadFailed"):mapSummary?t("loading"):t("objectNoMap")}</p>}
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
          {active?.state==="active"&&<ObjectMemory key={[active.object_id,active.revision,observations[0]?.decision_id].join("/")}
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
              <button disabled={suggestionBusy} onClick={()=>void loadSuggestions()}>{t("objectSuggestions")}</button>
              {suggestionError&&<p role="alert">{t("objectError")}</p>}
              {suggestions.length>0&&<><p>{t("objectSuggestionsHelp")}</p><ul>{suggestions.map(item=><li key={item.object_id}>
                <ObjectCardLink id={item.object_id}>{item.display_name}</ObjectCardLink> · {t(item.category==="compatible"?"objectCompatible":item.category==="conflict"?"objectIncompatible":"objectUnknown")}
              </li>)}</ul>{suggestionCursor&&<button disabled={suggestionBusy} onClick={()=>void loadSuggestions(suggestionCursor)}>{t("objectMore")}</button>}</>}
              </>:<p>{t("objectNone")}</p>}
            {observations.length>0&&<details>
              <summary>{t("objectObservationHistory")}</summary>
              <ul className={styles.objectList}>{observations.map(row=>{
                const context=row.room_context;
                const room=row.observed_room;
                return <li key={row.decision_id} style={{overflowWrap:"anywhere"}}>
                  {row.evidence.frame_ref.source_id} · #{row.evidence.frame_ref.sequence} · {new Date(row.created_ms).toLocaleString(lang)} · r{row.catalog_revision} · {t(row.association_status==="confirmed"?"objectConfirmed":"objectRevoked")}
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
              <label>{t("objectReason")} <input value={reason} maxLength={512} onChange={event=>setReason(event.target.value)}/></label>
              <ol className={styles.objectList}>{history.map(event=><li key={event.revision}>
                <span>#{event.revision} · {event.action} · {event.object.display_name}</span>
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
