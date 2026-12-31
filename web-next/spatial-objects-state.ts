import { useEffect, useRef, useState } from "react";
import { type Translate } from "./messages";
import { type LocationValue } from "./spatial-locations";
import { type MapHit } from "./spatial-geometry";
import { validRecord, type MapRecord, type Summary } from "./spatial-maps";
import { api, type Transport } from "./stream";
import { endpoint,mapRef,mutationOptions,objectUrl,readOptions,refKey,sameMap,
  type Category,type Geometry,type HistoryEvent,type MapRef,type ObjectObservation,type ObjectProposal,type ObjectRecord,type PlacementInput } from "./spatial-objects-contract";

export type Draft = Pick<ObjectRecord,"display_name"|"category_id"|"room_id"|"building_id"|"level_id"|"mobility"|"aliases"> & {placement:PlacementInput|null};
const blank = (map?:Pick<Summary,"building"|"level"|"room">):Draft => ({
  display_name:"",category_id:"unknown",aliases:[],room_id:map?.room??null,
  building_id:map?.building??null,level_id:map?.level??null,mobility:"unknown",placement:null,
});
const editable = (record:ObjectRecord):Draft => {
  const {display_name,category_id,aliases,room_id,building_id,level_id,mobility,current_placement}=record;
  const placement=current_placement&&(({map,frame_id,unit,axes,geometry,method,space}:PlacementInput)=>({map,frame_id,unit,axes,geometry,method,space}))(current_placement);
  return {display_name,category_id,aliases,room_id,building_id,level_id,mobility,placement};
};
const equal = (a:unknown,b:unknown) => JSON.stringify(a)===JSON.stringify(b);
const status = (error:unknown) => typeof error==="object"&&error!==null&&"status" in error?error.status:undefined;
const encode=encodeURIComponent;
export const query=(params:Record<string,string>)=>"?" + new URLSearchParams(params).toString();

export type ObjectProps = Transport & {
  maps: Summary[]; selectedMap?: Summary; initialObject?: string; initialRoom?: string; onMapChange?: (map?: Summary, objectId?: string) => void; t:Translate;
  onDirty:(dirty:boolean)=>void; onCamera?:(source:string,device:string | undefined,id:string,map?:MapRef)=>void;
};

export function useObjectEditor({request,uuid,maps,selectedMap,initialObject,t,onDirty,onMapChange}:ObjectProps) {
  const [mapSelection,setMapSelection]=useState(selectedMap?refKey(selectedMap):"");
  const mapSummary=maps.find(item=>refKey(item)===mapSelection);
  const [map,setMap]=useState<MapRecord>();
  const currentMap=map&&mapSummary&&sameMap({...map.document,sha256:map.sha256},mapSummary)?map:undefined;
  const [mapFailed,setMapFailed]=useState(false);
  const [categories,setCategories]=useState<Category[]>([]);
  const [rows,setRows]=useState<ObjectRecord[]>([]);
  const [cursor,setCursor]=useState<string|null>(null);
  const [active,setActive]=useState<ObjectRecord>();
  const [draft,setDraft]=useState<Draft>(()=>blank(selectedMap));
  const [base,setBase]=useState<Draft>(()=>blank(selectedMap));
  const [undo,setUndo]=useState<Draft[]>([]);
  const [redo,setRedo]=useState<Draft[]>([]);
  const [proposals,setProposals]=useState<ObjectProposal[]>([]);
  const [proposalCursor,setProposalCursor]=useState<string|null>(null);
  const [history,setHistory]=useState<HistoryEvent[]>([]);
  const [historyCursor,setHistoryCursor]=useState<string|null>(null);
  const [historyMarker,setHistoryMarker]=useState<PlacementInput|null>(null);
  const [observations,setObservations]=useState<ObjectObservation[]>([]);
  const [mode,setMode]=useState<Geometry["kind"]|null>(null);
  const [hits,setHits]=useState<MapHit[]>([]);
  const [selectedHit,setSelectedHit]=useState<MapHit>();
  const [pending,setPending]=useState(false);
  const [error,setError]=useState<"conflict"|"failed"|"saved">();
  const [reload,setReload]=useState(0);
  const [pickMiss,setPickMiss]=useState(false);
  const mutationKeys=useRef(new Map<string,string>());
  const initialLoaded=useRef<string|undefined>(undefined);
  const busyRef=useRef(false);
  const dirty=!equal(draft,base);
  const placement=draft.placement;
  const geometry=placement?.geometry;
  const geometryOnMap=Boolean(currentMap&&placement&&sameMap(placement.map,{...currentMap.document,sha256:currentMap.sha256}));
  const mapRefValue=mapSummary&&mapRef(mapSummary);
  const activeId=active?.object_id;
  const activeRevision=active?.revision;

  useEffect(()=>{onDirty(dirty);return()=>onDirty(false);},[dirty,onDirty]);
  useEffect(()=>{
    if(!dirty)return;
    const before=(event:BeforeUnloadEvent)=>{event.preventDefault();};
    window.addEventListener("beforeunload",before);
    return()=>window.removeEventListener("beforeunload",before);
  },[dirty]);
  function edit(next:Draft) {
    if(equal(draft,next))return;
    setUndo(items=>[...items.slice(-39),draft]);setRedo([]);setDraft(next);setError(undefined);
  }
  function initializeLocation(value:LocationValue) {
    const initialize = (item:Draft):Draft => item.building_id || item.level_id || item.room_id
      ? item : {...item, building_id:value.building || null, level_id:value.level || null, room_id:value.room || null};
    setDraft(initialize); setBase(initialize);
    setUndo(items=>items.map(initialize)); setRedo(items=>items.map(initialize));
  }
  function undoLocal() {
    if(!undo.length)return;
    setRedo(items=>[draft,...items]);setDraft(undo[undo.length-1]);setUndo(items=>items.slice(0,-1));
  }
  function redoLocal() {
    if(!redo.length)return;
    setUndo(items=>[...items,draft]);setDraft(redo[0]);setRedo(items=>items.slice(1));
  }
  const mayDiscard=()=>!dirty||window.confirm(t("objectDraft"));
  function restoreDraft() {
    setDraft(base);setUndo([]);setRedo([]);setError(undefined);setHits([]);setSelectedHit(undefined);
  }
  function open(record?:ObjectRecord) {
    if(!mayDiscard())return false;
    initialLoaded.current=onMapChange?record?.object_id:initialObject;
    setActive(record);
    const value=record?editable(record):blank(currentMap?.document ?? mapSummary);
    setDraft(value);setBase(value);setUndo([]);setRedo([]);setError(undefined);setHits([]);setSelectedHit(undefined);setHistoryMarker(null);
    setMode(null);
    const match=record?.current_placement&&maps.find(item=>sameMap(item,record.current_placement!.map));
    if(match)setMapSelection(refKey(match));
    onMapChange?.(match||mapSummary,record?.object_id);
    return true;
  }
  function chooseMap(value:string) {
    if(!mayDiscard())return false;
    onMapChange?.(maps.find(item=>refKey(item)===value),activeId);
    setMapSelection(value);setHits([]);setSelectedHit(undefined);setHistoryMarker(null);setMapFailed(false);
    restoreDraft();
    if (!active) {
      const next = blank(maps.find(item=>refKey(item)===value));
      setDraft(next); setBase(next);
    }
    return true;
  }
  function updatePlacement(next:Geometry,method:PlacementInput["method"]) {
    if(!currentMap||currentMap.document.status==="invalid")return;
    const {document:doc,sha256}=currentMap;
    edit({...draft,placement:{map:mapRef({...doc,sha256}),frame_id:doc.frame.id,unit:doc.frame.unit,axes:doc.frame.axes,geometry:next,method}});
  }
  function changeTool(tool:Geometry["kind"]) {
    setMode(tool);setHits([]);setSelectedHit(undefined);setPickMiss(false);
    if(tool==="unknown"){
      if(currentMap)updatePlacement({kind:"unknown"},"manual_point");
      else if(!active?.current_placement)edit({...draft,placement:null});
      setMode(null);
    }
  }
  function cancelPick(){setHits([]);setPickMiss(false);setSelectedHit(undefined);setMode(null);}
  function useHit(hit:MapHit) {
    if(mode==="mesh_reference"&&!currentMap?.document.layers.some(layer=>layer.layer_id===hit.layerId&&layer.kind==="mesh")){setPickMiss(true);return;}
    setSelectedHit(hit);setHits([]);
    if(mode==="point")updatePlacement({kind:"point",point:hit.point},"manual_point");
    else if(mode==="polygon"){
      const previous=geometryOnMap&&geometry?.kind==="polygon"?geometry.vertices:[];
      if(previous.length<128)updatePlacement({kind:"polygon",vertices:[...previous,hit.point]},"manual_shape");
    }else if(mode==="oriented_box"){
      if(currentMap?.document.frame.unit!=="cell")updatePlacement({
        kind:"oriented_box",center:hit.point,size:geometryOnMap&&geometry?.kind==="oriented_box"?geometry.size:[0.5,0.5,0.5],
        orientation:geometryOnMap&&geometry?.kind==="oriented_box"?geometry.orientation:[0,0,0,1]},"manual_shape");
    }else if(mode==="mesh_reference"&&!hit.cell)updatePlacement({kind:"mesh_reference",layer_id:hit.layerId},"source_anchor");
  }
  function pick(intersections:MapHit[]){
    if(!mode||mode==="unknown")return;
    const candidates=mode==="mesh_reference"?intersections.filter(hit=>currentMap?.document.layers.some(layer=>layer.layer_id===hit.layerId&&layer.kind==="mesh")):intersections;
    setPickMiss(candidates.length===0);setHits(candidates);
    if(candidates.length===1)useHit(candidates[0]);
  }
  const readyGeometry=!geometry||geometry.kind!=="polygon"||(geometry.vertices.length>=3&&new Set(geometry.vertices.map(point=>JSON.stringify(point))).size>=3);
  const validAliases=draft.aliases.map(alias=>alias.trim()).filter(Boolean);
  const canSave=Boolean(draft.display_name.trim()&&categories.some(category=>category.category_id===draft.category_id)&&readyGeometry&&draft.display_name.length<=128&&
    validAliases.length<=32&&validAliases.every(alias=>alias.length<=128)&&active?.state!=="merged");

  useEffect(()=>{
    const abort=new AbortController();
    request<{categories:Category[]}>(endpoint+"/categories",readOptions(abort.signal)).then(result=>{
      if(!abort.signal.aborted)setCategories(result.categories);
    }).catch(()=>{if(!abort.signal.aborted)setError("failed");});
    return()=>abort.abort();
  },[request]);
  useEffect(()=>{
    const abort=new AbortController();
    request<{objects:ObjectRecord[];next_cursor:string|null}>(endpoint,readOptions(abort.signal)).then(result=>{
      if(!abort.signal.aborted){setRows(result.objects);setCursor(result.next_cursor);}
    }).catch(()=>{if(!abort.signal.aborted)setError("failed");});
    return()=>abort.abort();
  },[request,reload]);
  useEffect(()=>{
    if(!initialObject||initialLoaded.current===initialObject||!/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(initialObject))return;
    const abort=new AbortController();
    request<ObjectRecord>(objectUrl(initialObject),readOptions(abort.signal)).then(record=>{
      if(abort.signal.aborted||initialLoaded.current===initialObject)return;
      initialLoaded.current=initialObject;
      const value=editable(record);
      setActive(record);setDraft(value);setBase(value);setMode(null);
      setUndo([]);setRedo([]);setHits([]);setSelectedHit(undefined);
      const match=record.current_placement&&maps.find(item=>sameMap(item,record.current_placement!.map));
      if(match)setMapSelection(refKey(match));
    }).catch(()=>{if(!abort.signal.aborted)setError("failed");});
    return()=>abort.abort();
  },[request,initialObject,maps]);
  useEffect(()=>{
    if(!mapSummary)return;
    const abort=new AbortController();
    const path=api+"/maps/"+encode(mapSummary.map_id)+"/"+encode(mapSummary.revision);
    request<MapRecord>(path,readOptions(abort.signal)).then(result=>{
      if(!validRecord(result,mapSummary))throw Error("map");
      if(!abort.signal.aborted){setMap(result);setMapFailed(false);}
    }).catch(()=>{if(!abort.signal.aborted)setMapFailed(true);});
    return()=>abort.abort();
  },[request,mapSummary]);
  useEffect(()=>{
    if(!mapSummary)return;
    const abort=new AbortController();
    request<{proposals:ObjectProposal[];next_cursor:string|null}>(endpoint+"/proposals"+query({map_id:mapSummary.map_id}),readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted){setProposals(result.proposals);setProposalCursor(result.next_cursor);}})
      .catch(()=>{if(!abort.signal.aborted)setProposals([]);});
    return()=>abort.abort();
  },[request,mapSummary,reload]);
  useEffect(()=>{
    if(!activeId){setHistory([]);setObservations([]);return;}
    const abort=new AbortController();
    setHistory([]);setObservations([]);
    request<{events:HistoryEvent[];next_cursor:string|null}>(objectUrl(activeId)+"/history",readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted){setHistory(result.events);setHistoryCursor(result.next_cursor);}})
      .catch(()=>{if(!abort.signal.aborted)setError("failed");});
    request<{observations:ObjectObservation[]}>(api+"/observations"+query({object_id:activeId}),readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted)setObservations(result.observations);}).catch(()=>{});
    return()=>abort.abort();
  },[request,activeId,activeRevision]);

  async function mutate<T>(url:string,body:object,method="POST"):Promise<T>{
    const key=JSON.stringify([url,body,method]);
    let operation=mutationKeys.current.get(key);
    if(!operation){
      if(mutationKeys.current.size>=128){const oldest=mutationKeys.current.keys().next().value;if(oldest)mutationKeys.current.delete(oldest);}
      operation=uuid();mutationKeys.current.set(key,operation);
    }
    const result=await request<T>(url,mutationOptions({...body,idempotency_key:operation},method));
    mutationKeys.current.delete(key);
    return result;
  }
  async function run(operation:()=>Promise<void>){
    if(busyRef.current)return;
    busyRef.current=true;setPending(true);setError(undefined);
    try{await operation();}
    catch(error){setError(status(error)===409?"conflict":"failed");}
    finally{busyRef.current=false;setPending(false);}
  }
  function apply(record:ObjectRecord){
    setActive(record);const value=editable(record);setBase(value);setDraft(value);
    setUndo([]);setRedo([]);setMode(null);setError("saved");setReload(n=>n+1);
  }
  function save(){
    if(!canSave)return;
    void run(async()=>{
      const {placement,...rawFields}=draft;
      const fields={...rawFields,aliases:[...new Set(validAliases)]};
      const {placement:oldPlacement,...oldFields}=base;
      if(!active){
        apply(await mutate<ObjectRecord>(endpoint,{...fields,display_name:fields.display_name.trim(),...(placement?{initial_placement:placement}:{})}));return;
      }
      const changedPlacement=placement&&!equal(placement,oldPlacement);
      const changedFields=!equal(fields,oldFields);
      if(changedFields||changedPlacement){
        apply(await mutate<ObjectRecord>(objectUrl(active.object_id),{
          ...(changedFields?{...fields,display_name:fields.display_name.trim()}:{}),
          ...(changedPlacement?{placement}:{}),expected_revision:active.revision},"PATCH"));
      }
    });
  }
  function reloadRecord(){
    if(!active)return;
    void run(async()=>{
      const record=await request<ObjectRecord>(objectUrl(active.object_id),readOptions());
      setActive(record);setBase(editable(record));setUndo([]);setRedo([]);
    });
  }
  function recordAction(path:string,body:object,reason:string,method="POST"){
    if(!active||dirty||!reason.trim())return;
    void run(async()=>{
      apply(await mutate<ObjectRecord>(objectUrl(active.object_id)+path,{...body,expected_revision:active.revision,reason:reason.trim()},method));
    });
  }
  function moreObjects(){if(cursor)void run(async()=>{
    const result=await request<{objects:ObjectRecord[];next_cursor:string|null}>(endpoint+query({cursor}),readOptions());
    setRows(items=>[...items,...result.objects]);setCursor(result.next_cursor);
  });}
  function moreHistory(){if(active&&historyCursor)void run(async()=>{
    const result=await request<{events:HistoryEvent[];next_cursor:string|null}>(objectUrl(active.object_id)+"/history"+query({cursor:historyCursor}),readOptions());
    setHistory(items=>[...items,...result.events]);setHistoryCursor(result.next_cursor);
  });}
  function importProposals(annotations?:File){if(mapRefValue)void run(async()=>{
    if(annotations&&annotations.size>1024*1024)throw Error("annotations");
    const extra=annotations?{annotations:JSON.parse(await annotations.text())}:{};
    await mutate(endpoint+"/import-proposals",{map:mapRefValue,...extra});setReload(n=>n+1);
  });}
  function revokeObservation(observation:ObjectObservation){void run(async()=>{
    await request(api+"/observations/"+encode(observation.observation_id)+"/revoke",mutationOptions({decision_id:observation.decision_id}));
    if(activeId){
      const value=await request<{observations:ObjectObservation[]}>(api+"/observations"+query({object_id:activeId}),readOptions());
      setObservations(value.observations);
    }
  });}
  function exportCatalog(){void run(async()=>{
    const result=await request<object>(endpoint+"/export",readOptions());
    const url=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="vision-object-catalog.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });}
  function importCatalog(file:File){if(!dirty)void run(async()=>{
    if(file.size>16*1024*1024)throw Error("catalog_size");
    await request(endpoint+"/import",mutationOptions(JSON.parse(await file.text())));
    setReload(n=>n+1);setError("saved");
  });}
  function moreProposals(){if(mapSummary&&proposalCursor)void run(async()=>{
    const result=await request<{proposals:ObjectProposal[];next_cursor:string|null}>(endpoint+"/proposals"+query({map_id:mapSummary.map_id,cursor:proposalCursor}),readOptions());
    setProposals(items=>[...items,...result.proposals]);setProposalCursor(result.next_cursor);
  });}
  function decideProposal(proposal:ObjectProposal,decision:"accept"|"reject",name:string,category:string,onDone:()=>void){
    if(dirty||(decision==="accept"&&!name.trim()))return;
    void run(async()=>{
      const result=await mutate<ObjectProposal>(endpoint+"/proposals/"+encode(proposal.proposal_id)+"/decision",{
        decision,...(decision==="accept"?{display_name:name.trim(),category_id:category}:{})});
      setReload(n=>n+1);onDone();
      if(result.object_id&&decision==="accept")apply(await request<ObjectRecord>(objectUrl(result.object_id),readOptions()));
    });
  }
  return {mapSelection,mapSummary,currentMap,mapFailed,categories,rows,cursor,active,activeId,draft,dirty,
    undo,redo,history,historyCursor,historyMarker,setHistoryMarker,observations,mode,hits,selectedHit,pending,error,pickMiss,
    placement,geometry,geometryOnMap,mapRefValue,canSave,proposals,proposalCursor,edit,initializeLocation,undoLocal,redoLocal,mayDiscard,restoreDraft,
    open,chooseMap,updatePlacement,changeTool,cancelPick,useHit,pick,save,reloadRecord,recordAction,moreObjects,moreHistory,importProposals,moreProposals,decideProposal,revokeObservation,exportCatalog,importCatalog};
}
