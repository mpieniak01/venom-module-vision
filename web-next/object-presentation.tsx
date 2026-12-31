"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { type Frame, type Transport, api } from "./stream";
import { type Category, type ObjectRecord, endpoint, mutationOptions, readOptions, objectUrl } from "./spatial-objects-contract";
import { type Language, type Translate } from "./messages";
import styles from "./vision.module.css";
import { LocationFields, LocationProvider, type LocationValue } from "./spatial-locations";
import { ObjectMemory } from "./object-memory";

type Item = Frame["objects"][number];
const Names = createContext<{label:(item:Item)=>string;load:()=>void;open?:(id:string)=>void}>({label:item=>item.label,load:()=>{}});
export function CatalogNames({children,request,language,onOpen}:Readonly<{children:ReactNode;request:Transport["request"];language:Language;onOpen?:(id:string)=>void}>) {
  const [result,setResult]=useState<{request:Transport["request"];categories:Category[]}>();
  const categories=result?.request===request?result.categories:[];
  const checked=useRef<Transport["request"] | undefined>(undefined);
  const load=useCallback(()=>{
    if(checked.current===request)return;
    checked.current=request;
    void request<{categories:Category[]}>(endpoint+"/categories",readOptions())
      .then(value=>{if(checked.current===request)setResult({request,categories:value.categories});}).catch(()=>{});
  },[request]);
  return <Names.Provider value={{label:item=>item.category_labels?.[language]??(item.category_id!=="unknown"?categories.find(category=>category.category_id===item.category_id)?.labels[language]:undefined)??item.label,load,open:onOpen}}>{children}</Names.Provider>;
}

export function ObjectName({item,link}:Readonly<{item:Item;link?:string}>) {
  const names=useContext(Names);
  useEffect(()=>{if(item.category_id&&!item.category_labels)names.load();},[item.category_id,item.category_labels,names.load]);
  const confirmed=item.association_status==="confirmed"&&item.catalog_object_id&&item.object_display_name&&Number.isInteger(item.catalog_revision);
  const label=confirmed?item.object_display_name:names.label(item);
  return confirmed&&link?<ObjectCardLink id={item.catalog_object_id!} title={link}>{label}</ObjectCardLink>:<>{label}</>;
}

export function ObjectCardLink({id, title, children}: Readonly<{id: string; title?: string; children: ReactNode}>) {
  const {open} = useContext(Names);
  return <a href={"/vision?object=" + encodeURIComponent(id)} title={title} onClick={event => {
    if (!open || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    open(id);
  }}>{children}</a>;
}

const emptyRoom: LocationValue = {building: "", level: "", room: ""};
type BoundingBox=[number,number,number,number];
type ManualProps = Readonly<{frame?:Frame;t:Translate;request:Transport["request"]}>;
export function ManualObjectLink(props: ManualProps) {
  const ref = props.frame?.frame_ref;
  const [transport, setTransport] = useState({request:props.request, version:0});
  if (transport.request !== props.request) setTransport({request:props.request, version:transport.version + 1});
  const session = JSON.stringify([props.frame?.source_id, ref?.device_id, props.frame?.session_id, ref?.epoch, ref?.transport_epoch, transport.version]);
  return <ManualLinkSession key={session} {...props}/>;
}

function ManualLinkSession({frame,t,request}: ManualProps) {
  const names=useContext(Names);
  const [frozen,setFrozen]=useState<Frame>();
  const [rows,setRows]=useState<ObjectRecord[]>([]);
  const [cursor,setCursor]=useState<string|null>(null);
  const [selected,setSelected]=useState("");
  const [track,setTrack]=useState<number|null>(null);
  const [roi,setRoi]=useState<BoundingBox|null>(null);
  const [start,setStart]=useState<[number,number]|null>(null);
  const [busy,setBusy]=useState(false);
  const [message,setMessage]=useState<"objectLinkDone"|"objectLinkExpired"|"objectLinkConflict"|"objectError">();
  const [linkedId,setLinkedId]=useState<string>();
  const [room,setRoom]=useState<LocationValue>(emptyRoom);
  const completeRoom = !!(room.building && room.level && room.room);
  const partialRoom = !!(room.building || room.level || room.room) && !completeRoom;
  const running=useRef(false);
  const ref=frozen?.frame_ref;
  const record=rows.find(row=>row.object_id===selected);
  const canFreeze=frame?.observation_capability===1&&frame.frame_ref?.modality==="rgb"&&
    frame.frame_ref.width===frame.width&&frame.frame_ref.height===frame.height&&frame.frame_ref.sequence===frame.sequence&&
    frame.frame_ref.source_id===frame.source_id&&frame.frame_ref.session_id===frame.session_id&&!!frame.images.rgb;
  function reset(){
    setFrozen(undefined);setTrack(null);setRoi(null);setStart(null);setSelected("");setRows([]);setCursor(null);setMessage(undefined);setLinkedId(undefined);setRoom(emptyRoom);
  }
  async function load(next?:string){
    const value=await request<{objects:ObjectRecord[];next_cursor:string|null}>(endpoint+(next?"?cursor="+encodeURIComponent(next):""),readOptions());
    setRows(old=>[...(next?old:[]),...value.objects.filter(row=>row.state==="active")]);setCursor(value.next_cursor);
  }
  async function action(run:()=>Promise<void>){
    if(running.current)return;
    running.current=true;setBusy(true);setMessage(undefined);
    try{await run();}
    catch(error){
      const conflict=typeof error==="object"&&error!==null&&"status" in error&&error.status===409;
      const data=conflict&&"data" in error?error.data:null;
      const revisionConflict=typeof data==="object"&&data!==null&&"detail" in data&&data.detail==="catalog_object_revision_conflict";
      setMessage(revisionConflict?"objectLinkConflict":conflict?"objectLinkExpired":"objectError");
    }
    finally{running.current=false;setBusy(false);}
  }
  function freeze(){
    if(!frame||!canFreeze)return;
    reset();setFrozen({...frame,images:{rgb:frame.images.rgb}});
    void action(()=>load());
  }
  function link(){
    if(!ref||!record||partialRoom||(track===null&&!roi))return;
    void action(async()=>{
      await request(api+"/observations/manual-link",mutationOptions({frame_ref:ref,object_id:record.object_id,catalog_revision:record.revision,...(completeRoom?{observed_room:{building_id:room.building,level_id:room.level,room_id:room.room}}:{}),...(track===null?{bbox:roi}:{track_id:track})}));
      setLinkedId(record.object_id);setMessage("objectLinkDone");
    });
  }
  function refreshRecord(){
    if(!record)return;
    void action(async()=>{
      const latest=await request<ObjectRecord>(objectUrl(record.object_id),readOptions());
      setRows(rows=>latest.state==="active"?rows.map(row=>row.object_id===latest.object_id?latest:row):rows.filter(row=>row.object_id!==latest.object_id));
      if(latest.state!=="active")setSelected("");
    });
  }
  function coordinate(event:React.PointerEvent<HTMLDivElement>):[number,number]{
    const rect=event.currentTarget.getBoundingClientRect();
    return [Math.max(0,Math.min(ref!.width,Math.round((event.clientX-rect.left)*ref!.width/rect.width))),
      Math.max(0,Math.min(ref!.height,Math.round((event.clientY-rect.top)*ref!.height/rect.height)))];
  }
  const box=track===null?roi:frozen?.objects.find(item=>item.track_id===track)?.bbox;
  if(!frozen)return frame?.observation_capability===1?<button disabled={!canFreeze} onClick={freeze} data-object-freeze>{t("objectFreeze")}</button>:null;
  return <section className={styles.objectManual} data-object-link-session>
    <div className={styles.scanActions}><button onClick={reset} disabled={busy}>{t("objectUnfreeze")}</button><small>{ref?.source_id} · {ref?.device_id} · #{ref?.sequence}</small></div>
    <p>{t("objectFrameRoi")}</p>
    <div className={styles.objectFrozenImage} onPointerDown={event=>{
      if(!ref||busy)return;
      event.currentTarget.setPointerCapture(event.pointerId);setStart(coordinate(event));setRoi(null);setTrack(null);
    }} onPointerUp={event=>{
      if(!start||!ref||busy)return;
      const end=coordinate(event);setStart(null);
      const next:BoundingBox=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];
      if(next[0]<next[2]&&next[1]<next[3])setRoi(next);
    }} onPointerCancel={()=>setStart(null)}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={frozen.images.rgb} alt={t("objectFreeze")} draggable={false}/>
      {box&&ref&&<span className={styles.objectFrozenBox} style={{left:box[0]/ref.width*100+"%",top:box[1]/ref.height*100+"%",width:(box[2]-box[0])/ref.width*100+"%",height:(box[3]-box[1])/ref.height*100+"%"}}/>}
    </div>
    <label>{t("objectDetection")} <select value={track??""} onChange={event=>{setTrack(event.target.value===""?null:Number(event.target.value));setRoi(null);}} disabled={busy}>
      <option value="">{t("objectManualRoi")}</option>{frozen.objects.map(item=><option key={item.track_id} value={item.track_id}>#{item.track_id} {item.object_display_name&&item.association_status==="confirmed"?item.object_display_name:names.label(item)}</option>)}
    </select></label>
    {track===null&&ref&&<fieldset className={styles.objectVector}><legend>{t("objectManualRoi")}</legend>
      {(["x1","y1","x2","y2"] as const).map((axis,i)=><label key={axis}>{axis}<input type="number" step={1} min={0} max={i%2===0?ref.width:ref.height} value={roi?.[i]??0} disabled={busy} onChange={event=>{
        const next:BoundingBox=roi?[...roi]:[0,0,0,0];next[i]=Math.max(0,Math.min(i%2===0?ref.width:ref.height,event.currentTarget.valueAsNumber||0));setRoi(next);
      }}/></label>)}
    </fieldset>}
    <label>{t("objectName")} <select value={selected} onChange={event=>setSelected(event.target.value)} disabled={busy}>
      <option value="">{t("objectNone")}</option>{rows.map(row=><option value={row.object_id} key={row.object_id}>{row.display_name} · {row.display_id}</option>)}
    </select></label>
    {cursor&&<button disabled={busy} onClick={()=>void action(()=>load(cursor))}>{t("objectMore")}</button>}
    <details>
      <summary>{t("objectObservedRoom")}</summary>
      <LocationProvider request={request}>
        <div className={styles.scanActions}>
          <LocationFields value={room} onChange={setRoom} disabled={busy || message==="objectLinkDone"} t={t}/>
          <button onClick={()=>setRoom(emptyRoom)} disabled={busy || message==="objectLinkDone"}>{t("objectClearRoom")}</button>
        </div>
      </LocationProvider>
    </details>
    <button disabled={busy||!record||partialRoom||(track===null&&(!roi||roi[0]>=roi[2]||roi[1]>=roi[3]))||message==="objectLinkDone"||message==="objectLinkConflict"} onClick={link}>{t("objectLink")}</button>
    {message&&<p role={message==="objectLinkDone"?"status":"alert"}>{t(message)}</p>}
    {message==="objectLinkConflict"&&<button disabled={busy} onClick={refreshRecord}>{t("objectReloadRecord")}</button>}
    {message==="objectLinkDone"&&linkedId&&<ObjectCardLink id={linkedId}>{t("objectOpen")}</ObjectCardLink>}
    {record&&<ObjectMemory key={[record.object_id,record.revision,linkedId].join("/")} id={record.object_id} request={request} t={t}/>}
  </section>;
}
