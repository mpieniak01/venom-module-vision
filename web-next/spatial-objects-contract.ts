import type { Frame } from "./spatial-maps";
import type { FrameRef } from "./stream";
import type { Point3 } from "./spatial-geometry";

export type MapRef = { map_id: string; revision: string; sha256: string };
export type Geometry = { kind:"point"; point:Point3 } | {kind:"polygon";vertices:Point3[]} |
  {kind:"oriented_box"; center:Point3; size:Point3; orientation:[number,number,number,number]} |
  {kind:"mesh_reference";layer_id:string} | {kind:"unknown"};
export type Category = { category_id:string; parent_id:string|null; labels:Record<"pl"|"en"|"de",string>; status:string };
export type PlacementInput = {
  map:MapRef;frame_id:string;unit:Frame["unit"];axes:Frame["axes"];geometry:Geometry;
  method:"manual_point"|"manual_shape"|"source_anchor";space?:null|{space_id:string;revision:string;sha256:string};
};
export type Placement = PlacementInput & {placement_id:string;status:"local"|"pending";created_ms:number;object_revision:number;error_bound_m?:number|null};
export type ObjectRecord = {
  object_id:string;display_id:string;category_id:string;display_name:string;aliases:string[];
  building_id:string|null;level_id:string|null;room_id:string|null;mobility:"fixed"|"movable"|"unknown";
  state:"active"|"archived"|"merged";revision:number;created_ms:number;updated_ms:number;
  merged_into:string|null;current_placement:Placement|null;
};
export type ObjectProposal = {
  proposal_id:string;map:MapRef;layer_id:string;raw_label:string;category_id:string;
  geometry:Geometry;frame_id:string;unit:Frame["unit"];axes:Frame["axes"];
  status:"pending"|"accepted"|"rejected";object_id:string|null;
};
export type HistoryEvent = {revision:number;action:string;created_ms:number;reason:string|null;object:ObjectRecord};
export type ObjectObservation = {
  room_context?: {name:string;snapshot:{revision:number;bindings:Array<{
    map:MapRef;zone_id?:string|null;zone_layer_id?:string|null;binding_state:"unchanged"|"historical"|"unknown";
  }>}}|null;
  observation_id:string;decision_id:string;object_id:string;catalog_revision:number;association_status:"confirmed"|"revoked";is_current?:boolean;created_ms:number;observed_room?:{building_id:string;level_id:string;room_id:string}|null;evidence:{frame_ref:FrameRef;raw_label:string|null;category_id:string|null;bbox:[number,number,number,number]}};
export type ObjectSuggestion = {object_id:string;display_name:string;revision:number;category_id:string;category:"compatible"|"conflict"|"unknown";appearance:"unknown";spatial:"unknown";reason:string};
export type ObjectSuggestionPage = {observation_id:string;decision_id:string;catalog_revision:number;candidates:ObjectSuggestion[];next_cursor:string|null};
export const sameMap = (a:MapRef,b:MapRef) => a.map_id===b.map_id && a.revision===b.revision && a.sha256===b.sha256;
export const mapRef = ({map_id,revision,sha256}:MapRef):MapRef => ({map_id,revision,sha256});
export const refKey = (ref:MapRef) => JSON.stringify([ref.map_id,ref.revision,ref.sha256]);
export const endpoint = "/api/vision/v1/objects";
export const objectUrl = (id:string) => endpoint + "/" + encodeURIComponent(id);
export const readOptions = (signal?:AbortSignal):RequestInit => ({method:"GET",cache:"no-store",redirect:"error",signal});
export function mutationOptions(body:object, method="POST"):RequestInit {
  return {method,cache:"no-store",redirect:"error",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)};
}
export function geometryPoints(geometry:Geometry):Point3[] {
  switch(geometry.kind) {
    case "point": return [geometry.point];
    case "polygon": return geometry.vertices;
    case "oriented_box": return [geometry.center];
    default:return [];
  }
}
export function boxEdges(box:Extract<Geometry,{kind:"oriented_box"}>):[Point3,Point3][] {
  const [x,y,z,w]=box.orientation;
  const corners=Array.from({length:8},(_,corner)=>{
    const [a,b,c]=box.size.map((value,axis)=>value*(corner&(1<<axis)?0.5:-0.5));
    const u=2*(y*c-z*b),v=2*(z*a-x*c),r=2*(x*b-y*a);
    return [box.center[0]+a+w*u+y*r-z*v,box.center[1]+b+w*v+z*u-x*r,box.center[2]+c+w*r+x*v-y*u] as Point3;
  });
  const result:[Point3,Point3][]=[];
  for(let corner=0;corner<8;corner++) for(let axis=0;axis<3;axis++) if(!(corner&(1<<axis))) result.push([corners[corner],corners[corner|(1<<axis)]]);
  return result;
}
