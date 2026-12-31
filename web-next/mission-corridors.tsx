import { useEffect, useState, type ReactNode } from "react";
import type { Translate } from "./messages";
import { GridPicker, mask } from "./mission-grid-picker";
import { api, type Transport } from "./stream";
import styles from "./mission-preview.module.css";

type Point = [number, number];
type Profile = {
  robot:"rider-pi"|"loona"; cells:number; mask:string[]; path:Point[];
  radius_m:number; margin_m:number; distance_m:number|null;
  reason:"hypothesis"|"start_clearance"|"goal_clearance"|"no_corridor";
};
type Result = {origin:Point; step:number; occupied:string[]|null; profiles:Profile[]};
type Props = {
  t:Translate; request:Transport["request"]; kind:"h40"|"quest";
  query:{room:object; binding_revision:number; source_index:number; map:{map_id:string;revision:string;sha256:string}};
};

const reasonKey = {
  hypothesis:"corridorArea", start_clearance:"corridorStart",
  goal_clearance:"corridorGoal", no_corridor:"corridorBlocked",
} as const;
const colors = {"rider-pi":"#59c9ff",loona:"#ffce70"};

function Compare({query, request, kind, t}: Readonly<Props>) {
  const [scale, setScale] = useState(50);
  const [points, setPoints] = useState<Point[]>([]);
  const [focus, setFocus] = useState("both");
  const [response, setResponse] = useState<{scope:string; body:string; result:Result|null}>();
  const params = {...query, h40_cell_m:kind==="h40" ? scale/1000 : undefined};
  const scope = JSON.stringify(params);
  const body = points.length===2 ? JSON.stringify({...params, start:points[0],goal:points[1]}) : scope;
  useEffect(() => {
    const controller = new AbortController();
    const {signal} = controller;
    request<Result>(api+"/missions/room-corridors", {
      method:"POST", cache:"no-store", headers:{"Content-Type":"application/json"}, body, signal,
    }).then(result=>{if (!signal.aborted) setResponse({scope,body,result});})
      .catch(()=>{if (!signal.aborted) setResponse({scope,body,result:null});});
    return ()=>controller.abort();
  }, [body,request,scope]);
  // Keep the picker focused across endpoint edits. Never reuse another map or an old route.
  const data = response?.scope===scope ? response.result : undefined;
  const ready = response?.body===body;
  const grid = data?.profiles[0].mask;
  const w = grid?.[0].length ?? 0, h = grid?.length ?? 0;
  const shown = data?.profiles.filter(p=>focus==="both" || p.robot===focus) ?? [];
  function choose(x:number,y:number) {
    if (!data || x<0 || y<0 || x>=w || y>=h) return;
    const point:Point = [data.origin[0]+x*data.step, data.origin[1]+y*data.step];
    setPoints(points.length===1 ? [points[0],point] : [point]);
  }
  function pixel([x,y]:Point): Point {
    if (!data) return [0,0];
    return [(x-data.origin[0])/data.step+.5,(y-data.origin[1])/data.step+.5];
  }
  return <>
    <div className={styles.roomFields}>
      <label>{t("corridorView")}<select value={focus} onChange={e=>setFocus(e.target.value)}>
        <option value="both">{t("corridorBoth")}</option>
        <option value="rider-pi">Rider Pi</option><option value="loona">Loona</option>
      </select></label>
      {kind==="h40" && <label>{t("corridorScale")}
        <select value={scale} onChange={e=>{setScale(Number(e.target.value)); setPoints([]);}}>
          {[40,50,60].map(mm=><option key={mm} value={mm}>{mm} mm</option>)}
        </select></label>}
    </div>
    {!data ? <p role="status">{t(data===null ? "roomError":"loading")}</p> : <>
      <GridPicker w={w} h={h} label={t("corridorPick")} choose={choose}>
        {data.occupied && <path d={mask(data.occupied,/#+/g)} fill="#a14951"/>}
        {shown.map(p=><path key={p.robot} d={mask(p.mask,/o+/g)} fill={colors[p.robot]} opacity={.39}/>)}
        {ready && shown.filter(p=>p.path.length>0).map(p=><polyline key={p.robot}
          points={p.path.map(pt=>pixel(pt).join(",")).join(" ")} fill="none"
          stroke={colors[p.robot]} strokeWidth={3} strokeLinejoin="round"
          strokeDasharray={p.robot==="loona" ? "5 4" : undefined} vectorEffect="non-scaling-stroke"/>)}
        {points.map((point,i)=>{
          const [x,y]=pixel(point);
          return <g key={i} transform={"translate("+x+" "+y+")"}>
            <circle r={Math.max(w,h)/42} fill="white"/>
            <text textAnchor="middle" dy=".35em" fontSize={Math.max(w,h)/29} fill="#081120">{i?"B":"A"}</text>
          </g>;
        })}
      </GridPicker>
      <p>{t("corridorPick")}</p>
      <output>{points.map((pt,i)=>(i?"B":"A")+" ("+pt.map(v=>kind==="h40"?v:v.toFixed(3)).join(", ")+")").join(" → ")}</output>
      <div aria-live="polite">{!ready ? t("loading") : shown.map(p=><p key={p.robot}>
        <strong><span style={{color:colors[p.robot]}}>● </span>{p.robot==="loona"?"Loona":"Rider Pi"}</strong>
        {" · "+Math.round(200*(p.radius_m+p.margin_m))+" cm · "+p.cells+" "+t("corridorCells")+" · "}
        {p.distance_m===null ? t(reasonKey[p.reason]) : "≈ "+p.distance_m.toFixed(2)+" m"}
      </p>)}</div>
      <small>{t("corridorCaution")} {t(kind==="h40"?"corridorUnknown":data.occupied?"corridorMesh":"corridorOutline")}</small>
    </>}
  </>;
}

export function Corridors({children,...props}:Readonly<Props & {children:ReactNode}>) {
  const [open,setOpen]=useState(false);
  return <>
    <button type="button" aria-expanded={open} onClick={()=>setOpen(!open)}>
      {props.t(open ? "corridorClose":"corridorOpen")}
    </button>
    {open ? <Compare {...props}/> : children}
  </>;
}
