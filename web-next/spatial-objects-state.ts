import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type Translate } from "./messages";
import { type LocationValue } from "./spatial-locations";
import { type MapHit } from "./spatial-geometry";
import { validRecord, type MapRecord, type Summary } from "./spatial-maps";
import { api, type Transport } from "./stream";
import { endpoint,mapRef,mutationOptions,objectUrl,readOptions,refKey,sameMap,
  type Category,type Geometry,type HistoryEvent,type MapRef,type ObjectObservation,type ObjectProposal,type ObjectRecord,type PlacementInput } from "./spatial-objects-contract";

export type Draft = Pick<ObjectRecord,"display_name"|"category_id"|"room_id"|"building_id"|"level_id"|"mobility"|"aliases"> & {placement:PlacementInput|null};
const blank = (map?:Pick<Summary,"building"|"level"|"room">, room?: LocationValue):Draft => {
  const location = room?.building ? room : map;
  return {
    display_name:"",category_id:"unknown",aliases:[],room_id:location?.room || null,
    building_id:location?.building || null,level_id:location?.level || null,mobility:"unknown",placement:null,
  };
};
const editable = (record:ObjectRecord):Draft => {
  const {display_name,category_id,aliases,room_id,building_id,level_id,mobility,current_placement}=record;
  const placement=current_placement&&(({map,frame_id,unit,axes,geometry,method,space}:PlacementInput)=>({map,frame_id,unit,axes,geometry,method,space}))(current_placement);
  return {display_name,category_id,aliases,room_id,building_id,level_id,mobility,placement};
};
const equal = (a:unknown,b:unknown) => JSON.stringify(a)===JSON.stringify(b);
const status = (error:unknown) => typeof error==="object"&&error!==null&&"status" in error?error.status:undefined;
const encode=encodeURIComponent;
export const query=(params:Record<string,string>)=>"?" + new URLSearchParams(params).toString();

type CatalogFilters = {category:string;room:string;showArchived:boolean};
type ReadState = "loading"|"ready"|"failed";
type ObjectPage = {objects:ObjectRecord[];next_cursor:string|null};
const noRows:ObjectRecord[]=[];

// A filter change invalidates both its page and continuation, even if a transport
// delivers a response after cancellation. Base pages keep map markers available.
function useObjectPages(request:Transport["request"],path:string|null,reload:number) {
  const [result,setResult]=useState<{request:Transport["request"];path:string;reload:number;value:ObjectPage|null}>();
  const controller=useRef<AbortController|null>(null);
  const received=result?.request===request&&result.path===path&&result.reload===reload?result:undefined;
  useEffect(()=>{
    if(!path)return;
    const abort=new AbortController();controller.current=abort;
    request<ObjectPage>(path,readOptions(abort.signal)).then(value=>{
      if(!abort.signal.aborted)setResult({request,path,reload,value});
    }).catch(()=>{if(!abort.signal.aborted)setResult({request,path,reload,value:null});});
    return()=>abort.abort();
  },[request,path,reload]);
  const cursor=received?.value?.next_cursor??null;
  async function more(){
    const abort=controller.current;
    if(!path||!cursor||!received?.value||!abort||abort.signal.aborted)return;
    const next=await request<ObjectPage>(path+"&cursor="+encode(cursor),readOptions(abort.signal));
    if(abort.signal.aborted)return;
    setResult(previous=>{
      if(!previous?.value||previous.request!==request||previous.path!==path||previous.reload!==reload||previous.value.next_cursor!==cursor)return previous;
      const items=new Map(previous.value.objects.map(row=>[row.object_id,row]));
      for(const row of next.objects){
        const known=items.get(row.object_id);
        if(!known||row.revision>=known.revision)items.set(row.object_id,row);
      }
      return {...previous,value:{objects:[...items.values()],next_cursor:next.next_cursor}};
    });
  }
  const state:ReadState=received?(received.value?"ready":"failed"):"loading";
  const mergeKnown=useCallback((incoming:ObjectRecord[])=>{
    if(!incoming.length)return;
    const known=new Map(incoming.map(row=>[row.object_id,row]));
    setResult(previous=>{
      if(!previous?.value||previous.request!==request||previous.path!==path||previous.reload!==reload)return previous;
      const objects=previous.value.objects.map(row=>{
        const newer=known.get(row.object_id);
        return newer&&newer.revision>row.revision?newer:row;
      });
      return objects.every((row,index)=>row===previous.value!.objects[index])?previous:
        {...previous,value:{...previous.value,objects}};
    });
  },[request,path,reload]);
  return {rows:received?.value?.objects??noRows,cursor,state,more,mergeKnown};
}

export type ObjectProps = Transport & {
  maps: Summary[]; selectedMap?: Summary; initialObject?: string; initialRoom?: string; onMapChange?: (map?: Summary, objectId?: string) => void; t:Translate;
  workspaceRoom?: LocationValue;
  onDirty:(dirty:boolean)=>void; onCamera?:(source:string,device:string | undefined,id:string,map?:MapRef)=>void;
};

export function useObjectEditor({request,uuid,maps,selectedMap,initialObject,t,onDirty,onMapChange,workspaceRoom}:ObjectProps,filters:CatalogFilters) {
  const [mapSelection,setMapSelection]=useState(selectedMap?refKey(selectedMap):"");
  const mapSummary=maps.find(item=>refKey(item)===mapSelection);
  const [map,setMap]=useState<MapRecord>();
  const currentMap=map&&mapSummary&&sameMap({...map.document,sha256:map.sha256},mapSummary)?map:undefined;
  const [mapFailed,setMapFailed]=useState(false);
  const [mapAttempt,setMapAttempt]=useState(0);
  const [categories,setCategories]=useState<Category[]>([]);
  const [categoryState,setCategoryState]=useState<ReadState>("loading");
  const [categoryAttempt,setCategoryAttempt]=useState(0);
  const [active,setActive]=useState<ObjectRecord>();
  const [draft,setDraft]=useState<Draft>(()=>blank(selectedMap, workspaceRoom));
  const [base,setBase]=useState<Draft>(()=>blank(selectedMap, workspaceRoom));
  const [undo,setUndo]=useState<Draft[]>([]);
  const [redo,setRedo]=useState<Draft[]>([]);
  const [proposals,setProposals]=useState<ObjectProposal[]>([]);
  const [proposalCursor,setProposalCursor]=useState<string|null>(null);
  const [detailReload,setDetailReload]=useState(0);
  const [historyResult,setHistoryResult]=useState<{key:string;events:HistoryEvent[];cursor:string|null}|{key:string;failed:true}>();
  const [historyMarker,setHistoryMarker]=useState<PlacementInput|null>(null);
  const [observationResult,setObservationResult]=useState<{key:string;rows:ObjectObservation[]|null}>();
  const [mode,setMode]=useState<Geometry["kind"]|null>(null);
  const [hits,setHits]=useState<MapHit[]>([]);
  const [selectedHit,setSelectedHit]=useState<MapHit>();
  const [pending,setPending]=useState(false);
  const [error,setError]=useState<"conflict"|"failed"|"saved"|"snapshot_conflict"|"snapshot_failed"|"exported"|"imported">();
  const [importReceipt,setImportReceipt]=useState<{objects:number;events:number;proposals:number}>();
  const [reload,setReload]=useState(0);
  const roomQuery = filters.room ? {room_id: filters.room, ...(workspaceRoom?.building && workspaceRoom.level ?
    {building_id: workspaceRoom.building, level_id: workspaceRoom.level} : {})} : {};
  const hasFilters=Boolean(filters.category||(!workspaceRoom&&filters.room)||filters.showArchived);
  const filterPath=hasFilters?endpoint+query({limit:"50",...(!filters.showArchived?{state:"active"}:{}),
    ...(filters.category?{category_id:filters.category}:{}),...roomQuery}):null;
  const basePage=useObjectPages(request,endpoint+query({state:"active",...(workspaceRoom ? roomQuery : {})}),reload);
  const filteredPage=useObjectPages(request,filterPath,reload);
  const sidebarPage=hasFilters?filteredPage:basePage;
  const mergeBase=basePage.mergeKnown;
  const mergeFiltered=filteredPage.mergeKnown;
  useEffect(()=>{
    mergeBase(filteredPage.rows);
    mergeFiltered(basePage.rows);
  },[basePage.rows,filteredPage.rows,mergeBase,mergeFiltered]);
  const rows=useMemo(()=>{
    const known=new Map(basePage.rows.map(row=>[row.object_id,row]));
    for(const row of hasFilters?filteredPage.rows:[]){
      const previous=known.get(row.object_id);
      if(!previous||row.revision>=previous.revision)known.set(row.object_id,row);
    }
    return [...known.values()];
  },[basePage.rows,filteredPage.rows,hasFilters]);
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
  const detailKey=JSON.stringify([activeId,activeRevision,detailReload]);
  const currentHistory=historyResult?.key===detailKey?historyResult:undefined;
  const history=currentHistory&&"events" in currentHistory?currentHistory.events:[];
  const historyCursor=currentHistory&&"cursor" in currentHistory?currentHistory.cursor:null;
  const historyState:ReadState=currentHistory?("failed" in currentHistory?"failed":"ready"):"loading";
  const currentObservations=observationResult?.key===detailKey?observationResult:undefined;
  const observations=currentObservations?.rows??[];
  const observationState:ReadState=currentObservations?(currentObservations.rows?"ready":"failed"):"loading";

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
    onDirty(false);
    initialLoaded.current=onMapChange?record?.object_id:initialObject;
    setActive(record);
    setDetailReload(n=>n+1);
    const value=record?editable(record):blank(currentMap?.document ?? mapSummary, workspaceRoom);
    setDraft(value);setBase(value);setUndo([]);setRedo([]);setError(undefined);setHits([]);setSelectedHit(undefined);setHistoryMarker(null);
    setMode(null);
    const match=record?.current_placement&&maps.find(item=>sameMap(item,record.current_placement!.map));
    if(match)setMapSelection(refKey(match));
    onMapChange?.(match||mapSummary,record?.object_id);
    return true;
  }
  function chooseMap(value:string) {
    if(!mayDiscard())return false;
    onDirty(false);
    onMapChange?.(maps.find(item=>refKey(item)===value),activeId);
    setMapSelection(value);setHits([]);setSelectedHit(undefined);setHistoryMarker(null);setMapFailed(false);
    restoreDraft();
    if (!active) {
      const next = blank(maps.find(item=>refKey(item)===value), workspaceRoom);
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
    const abort=new AbortController();setCategoryState("loading");
    request<{categories:Category[]}>(endpoint+"/categories",readOptions(abort.signal)).then(result=>{
      if(!abort.signal.aborted){setCategories(result.categories);setCategoryState("ready");}
    }).catch(()=>{if(!abort.signal.aborted)setCategoryState("failed");});
    return()=>abort.abort();
  },[request,categoryAttempt]);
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
    const abort=new AbortController();setMapFailed(false);
    const path=api+"/maps/"+encode(mapSummary.map_id)+"/"+encode(mapSummary.revision);
    request<MapRecord>(path,readOptions(abort.signal)).then(result=>{
      if(!validRecord(result,mapSummary))throw Error("map");
      if(!abort.signal.aborted){setMap(result);setMapFailed(false);}
    }).catch(()=>{if(!abort.signal.aborted)setMapFailed(true);});
    return()=>abort.abort();
  },[request,mapSummary,mapAttempt]);
  useEffect(()=>{
    if(!mapSummary)return;
    const abort=new AbortController();
    request<{proposals:ObjectProposal[];next_cursor:string|null}>(endpoint+"/proposals"+query({map_id:mapSummary.map_id}),readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted){setProposals(result.proposals);setProposalCursor(result.next_cursor);}})
      .catch(()=>{if(!abort.signal.aborted)setProposals([]);});
    return()=>abort.abort();
  },[request,mapSummary,reload]);
  useEffect(()=>{
    if(!activeId)return;
    const abort=new AbortController();
    request<{events:HistoryEvent[];next_cursor:string|null}>(objectUrl(activeId)+"/history",readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted)setHistoryResult({key:detailKey,events:result.events,cursor:result.next_cursor});})
      .catch(()=>{if(!abort.signal.aborted)setHistoryResult({key:detailKey,failed:true});});
    request<{observations:ObjectObservation[]}>(api+"/observations"+query({object_id:activeId,limit:"100"}),readOptions(abort.signal))
      .then(result=>{if(!abort.signal.aborted)setObservationResult({key:detailKey,rows:result.observations});})
      .catch(()=>{if(!abort.signal.aborted)setObservationResult({key:detailKey,rows:null});});
    return()=>abort.abort();
  },[request,activeId,detailKey]);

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
  async function run(operation:()=>Promise<void>,snapshot=false){
    if(busyRef.current)return;
    busyRef.current=true;setPending(true);setError(undefined);
    try{await operation();}
    catch(error){setError(snapshot?(status(error)===409?"snapshot_conflict":"snapshot_failed"):(status(error)===409?"conflict":"failed"));}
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
      const latest=editable(record);
      // Preserve fields actually edited by the operator and refresh untouched
      // values so that retry does not overwrite unrelated concurrent changes.
      const touched=Object.keys(draft).filter(key=>!equal(draft[key as keyof Draft],base[key as keyof Draft]));
      const next={...latest,...Object.fromEntries(touched.map(key=>[key,draft[key as keyof Draft]]))};
      setActive(record);setBase(latest);setDraft(next);setUndo([]);setRedo([]);setReload(n=>n+1);
    });
  }
  function recordAction(path:string,body:object,reason:string,method="POST"){
    if(!active||dirty||!reason.trim())return;
    void run(async()=>{
      apply(await mutate<ObjectRecord>(objectUrl(active.object_id)+path,{...body,expected_revision:active.revision,reason:reason.trim()},method));
    });
  }
  function moreObjects(){if(sidebarPage.cursor)void run(sidebarPage.more);}
  function moreHistory(){if(active&&historyCursor)void run(async()=>{
    const result=await request<{events:HistoryEvent[];next_cursor:string|null}>(objectUrl(active.object_id)+"/history"+query({cursor:historyCursor}),readOptions());
    setHistoryResult(previous=>{
      if(previous?.key!==detailKey||!("events" in previous))return previous;
      const events=new Map(previous.events.map(event=>[event.revision,event]));
      for(const event of result.events)events.set(event.revision,event);
      return {key:detailKey,events:[...events.values()],cursor:result.next_cursor};
    });
  });}
  function importProposals(annotations?:File){if(mapRefValue)void run(async()=>{
    if(annotations&&annotations.size>1024*1024)throw Error("annotations");
    const extra=annotations?{annotations:JSON.parse(await annotations.text())}:{};
    await mutate(endpoint+"/import-proposals",{map:mapRefValue,...extra});setReload(n=>n+1);
  });}
  function revokeObservation(observation:ObjectObservation){void run(async()=>{
    await request(api+"/observations/"+encode(observation.observation_id)+"/revoke",mutationOptions({decision_id:observation.decision_id}));
    setDetailReload(n=>n+1);
  });}
  function exportCatalog(){void run(async()=>{
    const result=await request<{schema_version:number;sha256:string;catalog:object}>(endpoint+"/export",readOptions());
    if(result.schema_version!==1||!result.catalog||!/^[a-f0-9]{64}$/.test(result.sha256))throw Error("catalog_format");
    const blob=new Blob([JSON.stringify(result)],{type:"application/json"});
    if(blob.size>16*1024*1024)throw Error("catalog_size");
    const url=URL.createObjectURL(blob);
    const a=document.createElement("a");a.href=url;a.download="vision-object-catalog.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    setError("exported");
  },true);}
  function importCatalog(file:File){if(!dirty)void run(async()=>{
    if(file.size>16*1024*1024)throw Error("catalog_size");
    const body=await file.text();
    const result=await request<{objects:number;events:number;proposals:number}>(endpoint+"/import",{...mutationOptions({}),body});
    setImportReceipt(result);setReload(n=>n+1);setDetailReload(n=>n+1);setError("imported");
  },true);}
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
  return {mapSelection,mapSummary,currentMap,mapFailed,categories,rows,sidebarRows:sidebarPage.rows,cursor:sidebarPage.cursor,
    catalogState:sidebarPage.state,categoryState,active,activeId,draft,dirty,importReceipt,
    undo,redo,history,historyState,historyCursor,historyMarker,setHistoryMarker,observations,observationState,detailReload,
    mode,hits,selectedHit,pending,error,pickMiss,retryCatalog:()=>setReload(n=>n+1),retryCategories:()=>setCategoryAttempt(n=>n+1),
    retryMap:()=>setMapAttempt(n=>n+1),retryDetails:()=>{setHistoryMarker(null);setDetailReload(n=>n+1);},
    placement,geometry,geometryOnMap,mapRefValue,canSave,proposals,proposalCursor,edit,initializeLocation,undoLocal,redoLocal,mayDiscard,restoreDraft,
    open,chooseMap,updatePlacement,changeTool,cancelPick,useHit,pick,save,reloadRecord,recordAction,moreObjects,moreHistory,importProposals,moreProposals,decideProposal,revokeObservation,exportCatalog,importCatalog};
}
