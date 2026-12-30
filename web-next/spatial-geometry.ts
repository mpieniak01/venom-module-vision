import type { Frame, Layer } from "./spatial-maps";

export type Point3 = [number, number, number];
export type Pixel = [number, number];
export type Camera = { yaw: number; pitch: number; zoom: number; x: number; y: number };
export type Ray = { origin: Point3; direction: Point3 };
export type MapHit = { layerId: string; point: Point3; cell?: [number, number] };
export type Projection = { project: (point: number[]) => Pixel; ray: (pixel: Pixel) => Ray; pixelsPerUnit: number };
export const initialCamera: Camera = { yaw: -0.5, pitch: 0.6, zoom: 1, x: 0, y: 0 };
export const PLAN_CAMERA: Camera = { yaw: 0, pitch: Math.PI / 2, zoom: 1, x: 0, y: 0 };
const subtract = (a: Point3, b: Point3): Point3 => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot = (a: Point3, b: Point3) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a: Point3, b: Point3): Point3 => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const along = (ray: Ray, distance: number): Point3 => ray.origin.map((value, i) => value + distance * ray.direction[i]) as Point3;
const epsilon = 1e-8;

export function frameAxes(frame: Frame) {
  const named = frame.axes.findIndex(axis => /^(?:[+-]?up|down)$/i.test(axis.trim()));
  const up = named < 0 ? 2 : named;
  const horizontal = up === 0 ? 1 : 0;
  const depth = up === 2 ? 1 : 2;
  const direction = (index: number) => /^(?:-|(?:image_)?left$|(?:image_)?down$|row$|back$)/i.test(frame.axes[index].trim()) ? -1 : 1;
  return { up, horizontal, depth, horizontalSign: direction(horizontal), depthSign: direction(depth), upSign: direction(up) };
}

export function layerVertices(layer: Layer): Point3[] {
  if (layer.kind !== "grid") return layer.vertices;
  // A grid is a two-dimensional array in native x/column, y/row coordinates.
  const [x,y] = layer.origin && layer.step !== null ? layer.origin : [0,0];
  const step = layer.origin && layer.step !== null ? layer.step : 1;
  return [[x,y,0], [x+layer.width*step,y,0], [x+layer.width*step,y+layer.height*step,0], [x,y+layer.height*step,0]];
}

export function sceneBounds(layers: Layer[], extra: number[][] = []): {center: Point3; radius: number} {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  const expand = (point: number[]) => point.forEach((value, axis) => {
    min[axis] = Math.min(min[axis], value);
    max[axis] = Math.max(max[axis], value);
  });
  for (const layer of layers) for (const point of layerVertices(layer)) expand(point);
  extra.forEach(expand);
  if (!min.every(Number.isFinite)) return { center: [0,0,0], radius: 1 };
  const center = min.map((value, axis) => (value + max[axis]) / 2) as Point3;
  return { center, radius: Math.hypot(...max.map((value, axis) => value - center[axis])) || 1 };
}

/** Orthographic world-to-screen and its exact inverse ray in the original frame. */
export function createProjection(frame: Frame, center: number[], radius: number, camera: Camera, width: number, height: number): Projection {
  const { up, horizontal, depth, horizontalSign, depthSign, upSign } = frameAxes(frame);
  const cosYaw = Math.cos(camera.yaw), sinYaw = Math.sin(camera.yaw);
  const cosPitch = Math.cos(camera.pitch), sinPitch = Math.sin(camera.pitch);
  const scale = (Math.min(width,height) / 2 - 20) / radius * camera.zoom;
  const toFrame = (x: number, y: number, z: number): Point3 => {
    const point: Point3 = [0,0,0];
    point[horizontal] = x * horizontalSign;
    point[depth] = y * depthSign;
    point[up] = z * upSign;
    return point;
  };
  const right = toFrame(cosYaw, -sinYaw, 0);
  const vertical = toFrame(sinYaw*sinPitch, cosYaw*sinPitch, cosPitch);
  const direction = toFrame(sinYaw*cosPitch, cosYaw*cosPitch, -sinPitch);
  const originX = width/2 + camera.x, originY = height/2 + camera.y;
  return {
    project: point => {
      const delta = point.map((value, axis) => value-center[axis]) as Point3;
      return [originX + dot(delta,right)*scale, originY-dot(delta,vertical)*scale];
    },
    ray: ([x,y]) => ({
      origin: center.map((value, axis) => value + (x-originX)/scale*right[axis] - (y-originY)/scale*vertical[axis]) as Point3,
      direction,
    }),
    pixelsPerUnit: scale,
  };
}

function rayPlane(ray: Ray, a: Point3, normal: Point3): Point3 | undefined {
  const length = Math.hypot(...normal);
  const denominator = dot(ray.direction,normal);
  if (!length || Math.abs(denominator) < epsilon*length) return;
  return along(ray,dot(subtract(a, ray.origin),normal)/denominator);
}

function triangleHit(ray: Ray, a: Point3, b: Point3, c: Point3) {
  const u = subtract(b,a), v = subtract(c,a);
  const normal = cross(u,v);
  const point = rayPlane(ray,a,normal);
  if (!point) return;
  const w = subtract(point,a);
  const uu = dot(u,u), vv = dot(v,v), uv = dot(u,v);
  const denominator = uu*vv-uv*uv;
  if (denominator <= 0) return;
  const alpha = (vv*dot(w,u)-uv*dot(w,v))/denominator;
  const beta = (uu*dot(w,v)-uv*dot(w,u))/denominator;
  if (alpha >= -epsilon && beta >= -epsilon && alpha+beta <= 1+epsilon) return point;
}

/** Planar polygon hit with concave outline support. Non-planar outlines are not surfaces. */
function polygonHit(ray: Ray, vertices: Point3[]) {
  const a = vertices[0];
  let normal: Point3 = [0,0,0];
  for (let i=1;i<vertices.length-1;i++) {
    normal = cross(subtract(vertices[i],a),subtract(vertices[i+1],a));
    if (Math.hypot(...normal) > epsilon) break;
  }
  const length = Math.hypot(...normal);
  if (length <= epsilon || vertices.some(vertex => Math.abs(dot(subtract(vertex,a),normal)/length) > 1e-6)) return;
  const point = rayPlane(ray,a,normal);
  if (!point) return;
  const drop = normal.map(Math.abs).indexOf(Math.max(...normal.map(Math.abs)));
  const [x,y] = [0,1,2].filter(axis => axis !== drop);
  let inside = false;
  for (let i=0,j=vertices.length-1;i<vertices.length;j=i++) {
    const b = vertices[i], c = vertices[j];
    const dx = c[x]-b[x], dy = c[y]-b[y];
    const cross2 = dx*(point[y]-b[y])-dy*(point[x]-b[x]);
    if (Math.hypot(dx,dy)>epsilon && Math.abs(cross2) <= epsilon*Math.hypot(dx,dy)
        && point[x]>=Math.min(b[x],c[x])-epsilon && point[x]<=Math.max(b[x],c[x])+epsilon
        && point[y]>=Math.min(b[y],c[y])-epsilon && point[y]<=Math.max(b[y],c[y])+epsilon) return point;
    if ((b[y]>point[y]) !== (c[y]>point[y]) && point[x] < (c[x]-b[x])*(point[y]-b[y])/(c[y]-b[y])+b[x]) inside=!inside;
  }
  return inside ? point : undefined;
}

/** All distinct intersections from the full, unsampled source geometry.
 * The caller must explicitly choose when several surfaces intersect the ray.
 */
export function hitTest(layers: Layer[], projection: Projection, pixel: Pixel, radiusPx = 5): MapHit[] {
  const ray = projection.ray(pixel);
  const hits: MapHit[] = [];
  for (const layer of layers) {
    if (layer.status === "invalid") continue;
    const points: Point3[] = [];
    const add = (point: Point3 | undefined) => {
      if (point) points.push(point);
    };
    if (layer.kind === "grid") {
      const point = rayPlane(ray,[0,0,0],[0,0,1]);
      if (!point) continue;
      const origin = layer.origin && layer.step !== null ? layer.origin : [0,0];
      const step = layer.origin && layer.step !== null ? layer.step : 1;
      if(origin[0]+step===origin[0]||origin[1]+step===origin[1])continue;
      const column = Math.floor((point[0]-origin[0])/step), row = Math.floor((point[1]-origin[1])/step);
      if (column>=0 && column<layer.width && row>=0 && row<layer.height)
        hits.push({layerId:layer.layer_id, point, cell:[column,row]});
      continue;
    }
    if (layer.kind === "polygon") add(polygonHit(ray,layer.vertices));
    else if (layer.kind === "mesh") for (const [a,b,c] of layer.triangles) add(triangleHit(ray,layer.vertices[a],layer.vertices[b],layer.vertices[c]));
    else {
      let nearest = radiusPx;
      let chosen: Point3 | undefined;
      let ambiguous = false;
      for (const vertex of layer.vertices) {
        const [x,y] = projection.project(vertex);
        const distance = Math.hypot(x-pixel[0],y-pixel[1]);
        if (distance<nearest-epsilon) { nearest=distance; chosen=vertex; ambiguous=false; }
        else if (chosen && Math.abs(distance-nearest)<epsilon && Math.hypot(...subtract(vertex,chosen))>epsilon) ambiguous=true;
      }
      if (!ambiguous) add(chosen);
    }
    points.sort((a,b)=>dot(subtract(a,b),ray.direction));
    for (let index=0;index<points.length;index++){
      const point=points[index];
      if(index===0||Math.hypot(...subtract(point,points[index-1]))>=1e-6)hits.push({layerId:layer.layer_id,point});
    }
  }
  return hits.sort((a,b) => dot(subtract(a.point,b.point),ray.direction));
}
