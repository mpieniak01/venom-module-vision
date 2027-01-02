import {useState} from "react";
import {translate, type Language} from "./messages";
import type {MapReference, RoomContext} from "./room-context";
import {TexturedRoomModel, type ModelTransform} from "./spatial-textured-model";
import {api} from "./stream";
import {OrbitPreview} from "./spatial-orbit";
import type {Frame, Layer} from "./spatial-maps";
import roomStyles from "./spatial-workspace.module.css";

type XY = [number, number];
type RobotRoomModel = {
  status: "estimated"; navigation_qualified: false;
  fixed_start?: import("./room-context").FixedStart;
  planning_grid?: {estimated_free_cells: number; occupied_cells: number; unknown_cells: number};
  architectural_surfaces?: {layer_id: string; source: "native_quest" | "group_scene"; semantic: string | null;
    vertices_right_up_back_m: [number, number, number][]}[];
  grid: {origin_xy_m: XY; cell_m: number; width: number; height: number; evidence: string[];
    occupied_candidate_cells: number; unknown_cells: number};
  landmarks: {floor: XY[]; cabinet_front: XY[]; furniture: {id: string; points: XY[]}[];
    rug_edges: XY[][]; rug_pattern: XY[][]; rider_reference: XY[]};
};
export type QuestGroupModel = {group_id: string; result_id: string; group_sha256?: string; glb_sha256?: string;
  map_ref: MapReference; colored_vertices: number;
  texture?: {area_fraction: number; textured_area_m2: number; total_area_m2: number;
    depth_supported_area_m2?: number | null; scene_visibility_only_area_m2?: number | null} | null};
type QuestSupplement = {
  status: "estimated"; operation_id: string; transform: ModelTransform;
  root: {capture_id: string; map: MapReference}; latest: {capture_id: string; map: MapReference};
  floor: XY[]; furniture: {id: string; points: XY[]}[];
  fit: {floor_rmse_m: number; floor_max_m: number; orthogonal_floor_rmse_m: number;
    door_check_max_m: number; window_check_max_m: number; ceiling_check_max_m: number;
    continuation_rmse_m: number; continuation_max_m: number; continuation_polygon_count: number};
  group_model?: QuestGroupModel | null;
};
export type ReferenceLayout = {
  schema_version: 1; status: "estimated"; quest: MapReference; h40: MapReference;
  profile_id: string; profile_revision: number; profile_sha256: string;
  floor: XY[]; furniture: {id: string; points: XY[]}[]; h40_contours: XY[][];
  rug_visible_area: XY[]; rug_edges: XY[][]; rug_pattern: XY[][]; calibration_outline: XY[]; cabinet_front: [XY, XY];
  rider: {position: XY; heading_point: XY; cabinet_projection: XY; distance_m: number};
  camera_verification?: {captured_at: string; rider_wheel_midpoint: XY; rider_stripe_heading_point: XY; rider_reference_gap_m: number; rider_pixel_pick_sensitivity_m: number; floor_check_error_m: number; xiaomi_holdout_matched: number; xiaomi_holdout_total: number; rider_camera_status: "reference_scene_matched"; loona_status: "not_observed"} | null;
  fit: {plane_holdout_rmse_m: number; lateral_estimate_difference_m: number; h40_bbox_rmse_m: number; h40_room_iou: number};
  quest_supplement?: QuestSupplement;
  robot_model?: RobotRoomModel;
};

export function layoutForSource(context: RoomContext | null, map: MapReference): ReferenceLayout | undefined {
  const layout = context?.reference_layout;
  return layout && [layout.quest, layout.h40].some(ref => ref.map_id === map.map_id && ref.revision === map.revision && ref.sha256 === map.sha256)
    ? layout : undefined;
}

function alignLayout(layout: ReferenceLayout): ReferenceLayout {
  const [start, end] = layout.cabinet_front;
  const normalAngle = Math.atan2(start[0] - end[0], end[1] - start[1]);
  // Use the nearest horizontal normal so reversing the front endpoints cannot flip the view.
  const angle = normalAngle - Math.round(normalAngle / Math.PI) * Math.PI;
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const rotate = ([x, y]: XY): XY => [cos * x + sin * y, -sin * x + cos * y];
  const rotatePaths = (paths: XY[][]) => paths.map(points => points.map(rotate));
  // SVG coordinates are [x, -z], so compose the corresponding 3D yaw.
  const rotateTransform = (transform: ModelTransform): ModelTransform => {
    const [x, y, z] = transform.rotation;
    const [tx, ty, tz] = transform.translation_m;
    return {rotation: [x.map((value, i) => cos*value-sin*z[i]), y, x.map((value, i) => sin*value+cos*z[i])],
      translation_m: [cos*tx-sin*tz, ty, sin*tx+cos*tz]};
  };
  return {
    ...layout,
    floor: layout.floor.map(rotate),
    furniture: layout.furniture.map(item => ({...item, points: item.points.map(rotate)})),
    h40_contours: rotatePaths(layout.h40_contours),
    quest_supplement: layout.quest_supplement ? {
      ...layout.quest_supplement,
      transform: rotateTransform(layout.quest_supplement.transform),
      floor: layout.quest_supplement.floor.map(rotate),
      furniture: layout.quest_supplement.furniture.map(item => ({...item, points: item.points.map(rotate)})),
    } : undefined,
    rug_visible_area: layout.rug_visible_area.map(rotate),
    rug_edges: rotatePaths(layout.rug_edges),
    rug_pattern: rotatePaths(layout.rug_pattern),
    calibration_outline: layout.calibration_outline.map(rotate),
    cabinet_front: [rotate(start), rotate(end)],
    camera_verification: layout.camera_verification ? {
      ...layout.camera_verification,
      rider_wheel_midpoint: rotate(layout.camera_verification.rider_wheel_midpoint),
      rider_stripe_heading_point: rotate(layout.camera_verification.rider_stripe_heading_point),
    } : undefined,
    rider: {
      ...layout.rider,
      position: rotate(layout.rider.position),
      heading_point: rotate(layout.rider.heading_point),
      cabinet_projection: rotate(layout.rider.cabinet_projection),
    },
  };
}

const observationLabels = {
  pl: {title: "Ostatnia obserwacja kamer", rider: "Rider-Pi · środek osi kół", stripe: "Kierunek wzdłuż linii dywanu", source: "Xiaomi · punkty kontrolne", camera: "Kamera Rider-Pi: zgodność sceny referencyjnej", loona: "Loona: pozycja nieustalona", gap: "Odległość od G (inny punkt robota)", pick: "Czułość wskazania kół ±3 px", floor: "Błąd kontroli skali dywanu"},
  de: {title: "Letzte Kamerabeobachtung", rider: "Rider-Pi · Radachsenmitte", stripe: "Richtung entlang des Teppichstreifens", source: "Xiaomi · Kontrollpunkte", camera: "Rider-Pi-Kamera: Referenzszene erkannt", loona: "Loona: Position unbekannt", gap: "Abstand zu G (anderer Roboterbezugspunkt)", pick: "Radpunktauswahl ±3 px", floor: "Fehler der Teppichmaßstabskontrolle"},
  en: {title: "Last camera observation", rider: "Rider-Pi · wheel axle midpoint", stripe: "Direction along the rug stripe", source: "Xiaomi · held-out points", camera: "Rider-Pi camera: reference scene matched", loona: "Loona: position unknown", gap: "Distance to G (different robot reference point)", pick: "Wheel pick sensitivity ±3 px", floor: "Rug scale check error"},
};

const path = (points: XY[]) => points.map(([x, y]) => `${x},${-y}`).join(" ");
const colors = {quest: "#70d6b8", h40: "#b59af5", rug: "#f4cb83", rider: "#39e9ff", cabinet: "#e3a873"};
const robotModelLabels = {
  pl: {title:"Uproszczony model robotów", note:"Warstwy pomiarów przeszkód", ready:"Przejezdność wg modelu · stały start G", scene:"Geometria Quest", depth:"Tylko pomiar głębi", multiple:"Nakładające się warstwy", unknown:"Brak pomiaru przeszkody", cell:"pole", candidates:"Pola potencjalnych przeszkód"},
  en: {title:"Simplified robot model", note:"Obstacle measurement layers", ready:"Model traversability · fixed start G", scene:"Quest geometry", depth:"Depth only", multiple:"Overlapping evidence", unknown:"No obstacle measurement", cell:"cell", candidates:"Potential obstacle cells"},
  de: {title:"Vereinfachtes Robotermodell", note:"Hindernismessschichten", ready:"Befahrbarkeit laut Modell · fester Start G", scene:"Quest-Geometrie", depth:"Nur Tiefenmessung", multiple:"Überlappende Evidenz", unknown:"Keine Hindernismessung", cell:"Zelle", candidates:"Potenzielle Hinderniszellen"},
};

export function RobotModelView({model, lang}: Readonly<{model: RobotRoomModel; lang: Language}>) {
  const text = robotModelLabels[lang];
  const {grid, landmarks} = model;
  const [x0, y0] = grid.origin_xy_m;
  const step = grid.cell_m, width = grid.width * step, height = grid.height * step;
  const fills = ["#c69c58", "#527b9f", "#d16b65"];
  const paths = [[], [], []] as string[][];
  const category = (value: string) => {
    const bits = Number(value);
    return bits === 0 ? -1 : bits === 4 ? 1 : (bits & (bits - 1)) !== 0 ? 2 : 0;
  };
  for (const [row, cells] of grid.evidence.entries()) {
    let start = 0;
    while (start < cells.length) {
      const kind = category(cells[start]);
      let end = start + 1;
      while (end < cells.length && category(cells[end]) === kind) end++;
      if (kind >= 0) {
        const x = x0 + start * step, y = -(y0 + (row + 1) * step);
        paths[kind].push(`M${x.toFixed(3)} ${y.toFixed(3)}h${((end-start)*step).toFixed(3)}v${step}h-${((end-start)*step).toFixed(3)}z`);
      }
      start = end;
    }
  }
  return <section data-robot-room-model style={{display:"grid",gap:7,padding:8,border:"1px solid #38536b",borderRadius:8}}>
    <strong>{text.title}</strong>
    <small>{model.planning_grid ? text.ready : text.note}</small>
    <svg viewBox={`${x0-.12} ${-y0-height-.12} ${width+.24} ${height+.24}`} role="img" aria-label={text.title} style={{width:"100%",maxHeight:480,background:"#0b1722",borderRadius:8}}>
      <rect x={x0} y={-y0-height} width={width} height={height} fill="#243345"/>
      {paths.map((commands, index)=><path key={fills[index]} d={commands.join(" ")} fill={fills[index]}/>)}
      <polygon points={path(landmarks.floor)} fill="none" stroke={colors.quest} strokeWidth=".035"/>
      {landmarks.furniture.map(item=><polygon key={item.id} points={path(item.points)} fill="none" stroke="#cfd9e2" strokeWidth=".025" strokeDasharray=".05 .03"/>)}
      {landmarks.rug_edges.map((points,i)=><polyline key={i} points={path(points)} fill="none" stroke={colors.rug} strokeWidth=".025" strokeDasharray=".08 .04"/>)}
      {landmarks.rug_pattern.map((points,i)=><polyline key={i} points={path(points)} fill="none" stroke="#0b1722" strokeWidth=".035"/>)}
      <polyline points={path(landmarks.cabinet_front)} fill="none" stroke={colors.cabinet} strokeWidth=".045"/>
      <polyline points={path(landmarks.rider_reference)} fill="none" stroke={colors.rider} strokeWidth=".035"/>
      <circle cx={landmarks.rider_reference[0][0]} cy={-landmarks.rider_reference[0][1]} r=".05" fill={colors.rider}/>
    </svg>
    <div style={{display:"flex",flexWrap:"wrap",gap:12,fontSize:".85em"}}>
      {[text.scene,text.depth,text.multiple,text.unknown].map((label,i)=><span key={label} style={{color:fills[i]??"#b0c0d0"}}>■ {label}</span>)}
    </div>
    <small>{grid.width} × {grid.height} · {text.cell} {(step*100).toFixed(0)} cm · {text.candidates}: {grid.occupied_candidate_cells.toLocaleString(lang)}</small>
  </section>;
}
const supplementLabels = {
  pl: {layer:"Quest · nowy skan", note:"Dopasowanie szacunkowe do wspólnego modelu. Położenie fizyczne wymaga niezależnych pomiarów.", floor:"Podłoga (RMS / maks.)", orthogonal:"Obrys prostokątny (RMS)", check:"Kontrola poza dopasowaniem (drzwi / okno / sufit)", continuation:"Relokalizacja w ramach serii (RMS, poligony)", group:"Model 3D zarejestrowanych fragmentów", noModel:"Brak modelu 3D z kolorem dla tej rewizji.", detail:"Wierzchołki z kolorem"},
  en: {layer:"Quest · new scan", note:"Estimated alignment to the shared model. Physical positioning requires independent measurements.", floor:"Floor (RMS / max)", orthogonal:"Rectilinear outline (RMS)", check:"Held-out checks (door / window / ceiling)", continuation:"Within-series relocalization (RMS, polygons)", group:"3D model of registered segments", noModel:"No colored 3D model for this revision.", detail:"Colored vertices"},
  de: {layer:"Quest · neuer Scan", note:"Geschätzte Ausrichtung am gemeinsamen Modell. Physische Positionierung erfordert unabhängige Messungen.", floor:"Boden (RMS / max.)", orthogonal:"Rechtwinkliger Umriss (RMS)", check:"Kontrollen (Tür / Fenster / Decke)", continuation:"Relokalisierung innerhalb der Serie (RMS, Polygone)", group:"3D-Modell registrierter Segmente", noModel:"Kein farbiges 3D-Modell für diese Revision.", detail:"Farbige Eckpunkte"},
};
const textureLabels = {
  pl: {coverage:"Powierzchnia z teksturą", supported:"Pokrycie potwierdzone głębią", visibility:"Pokrycie z widoczności sceny (szacunkowe)", meshArea:"powierzchnia całej siatki"},
  en: {coverage:"Textured surface area", supported:"Depth-supported coverage", visibility:"Scene-visibility coverage (estimated)", meshArea:"total mesh surface area"},
  de: {coverage:"Texturierte Fläche", supported:"Tiefengestützte Abdeckung", visibility:"Szenensichtbarkeit (geschätzt)", meshArea:"gesamte Netzfläche"},
};
const labels = {
  pl: {title:"Wspólna mapa referencyjna Quest i H40", rug:"Dywan · widoczny fragment i krawędzie", calibration:"Punkty pomiarowe A–D", stripe:"Czarna linia dywanu", cabinet:"Front szafki", pose:"Rider-Pi · punkt G (przód)", estimate:"Ostatnie potwierdzone ustawienie. Dopasowanie map szacunkowe.", details:"Dokładność dopasowania", plane:"Błąd powierzchni szafki (RMS)", lateral:"Różnica dwóch oszacowań położenia wzdłuż szafki", h40:"Błąd ramy H40 (RMS)", overlap:"Pokrycie obrysu H40 i Quest (IoU)", local:"Kalibracja dywanu, rewizja", source:"Geometria źródłowa"},
  de: {title:"Gemeinsame Quest- und H40-Referenzkarte", rug:"Teppich · sichtbarer Bereich und Kanten", calibration:"Messpunkte A–D", stripe:"Schwarzer Teppichstreifen", cabinet:"Schrankfront", pose:"Rider-Pi · Punkt G (Vorderseite)", estimate:"Zuletzt bestätigte Position. Geschätzte Kartenausrichtung.", details:"Ausrichtungsgenauigkeit", plane:"Fehler der Schrankfläche (RMS)", lateral:"Differenz der zwei seitlichen Positionsschätzungen", h40:"H40-Rahmenfehler (RMS)", overlap:"Überdeckung der H40- und Quest-Umrisse (IoU)", local:"Revision der Teppichkalibrierung", source:"Quellgeometrie"},
  en: {title:"Shared Quest and H40 reference map", rug:"Rug · visible portion and edges", calibration:"Measured points A–D", stripe:"Rug black stripe", cabinet:"Cabinet front", pose:"Rider-Pi · point G (front)", estimate:"Last confirmed placement. Estimated map alignment.", details:"Alignment accuracy", plane:"Cabinet surface error (RMS)", lateral:"Difference between two lateral position estimates", h40:"H40 frame error (RMS)", overlap:"H40 / Quest outline overlap (IoU)", local:"Rug calibration revision", source:"Source geometry"},
};

function roomInteriorPoint(floor: XY[]): readonly [number, number] | undefined {
  if (floor.length < 3) return undefined;
  const heights = [...new Set(floor.map(([, y]) => y))].sort((a, b) => a - b);
  if (heights.length < 2) return undefined;
  // Intersect a central scanline with the polygon, avoiding vertices.
  const middle = (heights[0] + heights[heights.length - 1]) / 2;
  const above = heights.find(y => y > middle);
  const y = heights.includes(middle) && above !== undefined ? (middle + above) / 2 : middle;
  const crossings = floor.flatMap(([x0, y0], index) => {
    const [x1, y1] = floor[(index + 1) % floor.length];
    if ((y0 > y) === (y1 > y)) return [];
    return [x0 + (y - y0) * (x1 - x0) / (y1 - y0)];
  }).sort((a, b) => a - b);
  let bestWidth = 0;
  let point: readonly [number, number] | undefined;
  // Consecutive pairs of crossings are inside even a concave floor.
  for (let i = 0; i + 1 < crossings.length; i += 2) {
    const width = crossings[i + 1] - crossings[i];
    if (width > bestWidth) {
      bestWidth = width;
      point = [(crossings[i] + crossings[i + 1]) / 2, -y];
    }
  }
  return point;
}

export function ReferenceTexturedModel({layout: sourceLayout, lang, embedded = false, showMetrics = true}: Readonly<{layout: ReferenceLayout; lang: Language; embedded?: boolean; showMetrics?: boolean}>) {
  const layout = alignLayout(sourceLayout);
  const supplement = layout.quest_supplement;
  const interiorPoint = roomInteriorPoint(layout.floor);
  const supplementText = supplementLabels[lang];
  const textureText = textureLabels[lang];
  const texture = supplement?.group_model?.texture;
  if (!supplement?.group_model) return <span>{supplementText.noModel}</span>;
  return <>
    {showMetrics && <>
      <strong>{supplementText.group} · {supplementText.detail}: {supplement.group_model.colored_vertices.toLocaleString(lang)}</strong>
      {texture && <span>{textureText.coverage}: {(texture.area_fraction*100).toFixed(1)}% · {texture.textured_area_m2.toFixed(1)} / {texture.total_area_m2.toFixed(1)} m² ({textureText.meshArea})</span>}
      {texture?.depth_supported_area_m2 != null && <span>{textureText.supported}: {texture.depth_supported_area_m2.toFixed(1)} m²</span>}
      {texture?.scene_visibility_only_area_m2 != null && <span>{textureText.visibility}: {texture.scene_visibility_only_area_m2.toFixed(1)} m²</span>}
    </>}
    <TexturedRoomModel url={`${api}/reconstruction/operations/${supplement.operation_id}/groups/${supplement.group_model.group_id}/results/${supplement.group_model.result_id}/artifacts/glb`} t={translate(lang)} transform={supplement.transform} interiorPoint={interiorPoint} embedded={embedded}/>
  </>;
}

export type ReferenceViewMode = "layout" | "passability" | "geometry" | "textures";
const modelLabels = {
  pl: {layout:"2D · układ", passability:"2D · przejezdność", geometry:"3D · uproszczone", textures:"3D · tekstury", views:"Widok modelu", geometryNote:"Powierzchnie architektoniczne z zapisanej geometrii Quest.", missing:"Brak danych dla tego widoku.", evidence:"Dowody przeszkód", occupancy:"Siatka przejezdności", model:"Gotowy model", texture:"Tekstury", sources:"Źródła modelu", areas:"Powierzchnia pól"},
  en: {layout:"2D · layout", passability:"2D · traversability", geometry:"3D · simplified", textures:"3D · textures", views:"Model view", geometryNote:"Architectural surfaces from the saved Quest geometry.", missing:"Data unavailable for this view.", evidence:"Obstacle evidence", occupancy:"Traversability grid", model:"Saved model", texture:"Textures", sources:"Model sources", areas:"Grid cell area"},
  de: {layout:"2D · Grundriss", passability:"2D · Befahrbarkeit", geometry:"3D · vereinfacht", textures:"3D · Texturen", views:"Modellansicht", geometryNote:"Architekturflächen aus der gespeicherten Quest-Geometrie.", missing:"Keine Daten für diese Ansicht.", evidence:"Hindernisnachweise", occupancy:"Befahrbarkeitsraster", model:"Gespeichertes Modell", texture:"Texturen", sources:"Modellquellen", areas:"Rasterfläche"},
};
export function referenceViewText(lang: Language) { return modelLabels[lang]; }

export function ReferenceViewTabs({mode, onMode, lang}: Readonly<{mode: ReferenceViewMode; onMode: (mode: ReferenceViewMode) => void; lang: Language}>) {
  const text = modelLabels[lang];
  const modes: ReferenceViewMode[] = ["layout", "passability", "geometry", "textures"];
  return <nav className={roomStyles.modelModes} aria-label={text.views}>
    {modes.map(value => <button key={value} aria-pressed={mode === value} onClick={() => onMode(value)}>{text[value]}</button>)}
  </nav>;
}

const geometryFrame: Frame = {id:"robot-room-model", unit:"m", handedness:"right", axes:["right","up","back"]};

function SimplifiedGeometry({model, lang}: Readonly<{model: RobotRoomModel | undefined; lang: Language}>) {
  const text = modelLabels[lang];
  const surfaces = (model?.architectural_surfaces ?? []).filter(surface => surface.source === "group_scene");
  const layers: Layer[] = surfaces.map(surface => ({layer_id:surface.layer_id, semantic:surface.semantic,
    source_id:"quest", source_revision:"derived", frame_id:geometryFrame.id, status:"pending", kind:"polygon",
    vertices:surface.vertices_right_up_back_m}));
  return <section data-room-simplified-geometry>
    <small>{text.geometryNote}</small>
    {layers.length ? <OrbitPreview layers={layers} frame={geometryFrame} t={translate(lang)} compact/> : <p role="status">{text.missing}</p>}
  </section>;
}

export function ReferenceLayoutView({layout: sourceLayout, lang, mode, showDetails = true}: Readonly<{layout: ReferenceLayout; lang: Language; mode?: ReferenceViewMode; showDetails?: boolean}>) {
  const [quest, setQuest] = useState(true);
  const [h40, setH40] = useState(true);
  const [rug, setRug] = useState(true);
  const [newQuest, setNewQuest] = useState(true);
  const [localMode, setLocalMode] = useState<ReferenceViewMode>("layout");
  const selectedMode = mode ?? localMode;
  const text = labels[lang];
  const observationText = observationLabels[lang];
  const layout = alignLayout(sourceLayout);
  const supplement = layout.quest_supplement;
  const supplementText = supplementLabels[lang];
  const bounds = [...layout.floor, ...layout.h40_contours.flat(), ...(supplement?.floor ?? [])];
  const xs = bounds.map(([x]) => x), ys = bounds.map(([,y]) => -y);
  const margin = .35;
  const left = Math.min(...xs) - margin, top = Math.min(...ys) - margin;
  const width = Math.max(...xs) - left + margin, height = Math.max(...ys) - top + margin;
  const {position: g, heading_point: tip, cabinet_projection: front} = layout.rider;
  const observation = layout.camera_verification;
  const dx = tip[0]-g[0], dy = tip[1]-g[1], length = Math.hypot(dx,dy);
  const ux = dx/length, uy = dy/length;
  const arrow: XY[] = [tip,[tip[0]-.12*ux-.065*uy,tip[1]-.12*uy+.065*ux],[tip[0]-.12*ux+.065*uy,tip[1]-.12*uy-.065*ux]];
  const midpoint: XY = [(g[0]+front[0])/2,(g[1]+front[1])/2];
  return <section data-room-reference-layout aria-label={text.title} style={{width:"100%",display:"grid",gap:8}}>
    {mode === undefined && <ReferenceViewTabs mode={selectedMode} onMode={setLocalMode} lang={lang}/>}
    {selectedMode === "layout" && <>
    <div style={{display:"flex",flexWrap:"wrap",gap:12}}>
      <label style={{color:colors.quest}}><input type="checkbox" checked={quest} onChange={event=>setQuest(event.target.checked)}/> Quest</label>
      {supplement && <label style={{color:"#69bfff"}}><input type="checkbox" checked={newQuest} onChange={event=>setNewQuest(event.target.checked)}/> {supplementText.layer}</label>}
      <label style={{color:colors.h40}}><input type="checkbox" checked={h40} onChange={event=>setH40(event.target.checked)}/> H40</label>
      <label style={{color:colors.rug}}><input type="checkbox" checked={rug} onChange={event=>setRug(event.target.checked)}/> {text.rug.split(" · ")[0]}</label>
    </div>
    <svg viewBox={`${left} ${top} ${width} ${height}`} role="img" aria-label={`${text.title} / ${text.pose}`} style={{width:"100%",maxHeight:570,background:"#0b1722",border:"1px solid #294457",borderRadius:8}}>
      <title>{text.title}</title>
      {quest && <g>
        <polygon points={path(layout.floor)} fill="#15352f" stroke={colors.quest} strokeWidth=".035"/>
        {layout.furniture.map(item=><polygon key={item.id} points={path(item.points)} fill="#728097" fillOpacity=".15" stroke="#8497af" strokeWidth=".025" strokeDasharray=".05 .04"/>)}
      </g>}
      {h40 && <g>{layout.h40_contours.map((points,i)=><polygon key={i} points={path(points)} fill="none" stroke={colors.h40} strokeWidth=".024" strokeDasharray=".055 .035" opacity=".8"/>)}</g>}
      {supplement && newQuest && <g data-quest-supplement-layer aria-label={supplementText.layer}>
        <polygon points={path(supplement.floor)} fill="none" stroke="#69bfff" strokeWidth=".034" strokeDasharray=".10 .03"/>
        {supplement.furniture.map(item=><polygon key={item.id} points={path(item.points)} fill="#69bfff" fillOpacity=".10" stroke="#69bfff" strokeWidth=".019" strokeDasharray=".04 .04"/>)}
      </g>}
      {rug && <g>
        <polygon points={path(layout.rug_visible_area)} fill={colors.rug} fillOpacity=".12"/>
        {layout.rug_edges.map((points,i)=><polyline key={i} points={path(points)} fill="none" stroke={colors.rug} strokeWidth=".045" strokeLinecap="round" strokeDasharray=".12 .05"/>)}
        <polygon points={path(layout.calibration_outline)} fill={colors.rug} fillOpacity=".16" stroke={colors.rug} strokeWidth=".023"/>
        {layout.calibration_outline.map(([x,y],i)=><g key={i}><circle cx={x} cy={-y} r=".026" fill={colors.rug}/><text x={x-.04} y={-y-.055} fontSize=".115" fill={colors.rug}>{"ABCD"[i]}</text></g>)}
        {layout.rug_pattern.map((points,i)=><polyline key={i} points={path(points)} fill="none" stroke="#080d13" strokeWidth=".052" strokeLinecap="round"/>)}
      </g>}
      <polyline points={path(layout.cabinet_front)} fill="none" stroke={colors.cabinet} strokeWidth=".055" strokeLinecap="round"/>
      <text x={(layout.cabinet_front[0][0]+layout.cabinet_front[1][0])/2-.06} y={-(layout.cabinet_front[0][1]+layout.cabinet_front[1][1])/2} fontSize=".11" fill={colors.cabinet} textAnchor="end">{text.cabinet}</text>
      <line x1={g[0]} y1={-g[1]} x2={front[0]} y2={-front[1]} stroke={colors.cabinet} strokeWidth=".017" strokeDasharray=".045 .045"/>
      <circle cx={front[0]} cy={-front[1]} r=".033" fill={colors.cabinet}/>
      <text x={midpoint[0]} y={-midpoint[1]+.30} fontSize=".12" textAnchor="middle" fill={colors.cabinet}>{centimetres(layout.rider.distance_m)}</text>
      <line x1={g[0]} y1={-g[1]} x2={tip[0]} y2={-tip[1]} stroke={colors.rider} strokeWidth=".047" strokeLinecap="round"/>
      <polygon points={path(arrow)} fill={colors.rider}/>
      <circle cx={g[0]} cy={-g[1]} r=".065" fill={colors.rider} stroke="#052c37" strokeWidth=".02"/>
      <text x={g[0]-.085} y={-g[1]-.105} fontSize=".125" fontWeight="600" fill={colors.rider} textAnchor="end" stroke="#0b1722" strokeWidth=".025" paintOrder="stroke">Rider-Pi · G</text>
      {observation && <g aria-label={observationText.rider}>
        <line x1={observation.rider_wheel_midpoint[0]} y1={-observation.rider_wheel_midpoint[1]} x2={observation.rider_stripe_heading_point[0]} y2={-observation.rider_stripe_heading_point[1]} stroke="#ffeb82" strokeWidth=".018" strokeDasharray=".055 .035"/>
        <circle cx={observation.rider_wheel_midpoint[0]} cy={-observation.rider_wheel_midpoint[1]} r=".038" fill="#ffeb82" stroke="#0b1722" strokeWidth=".012"/>
        <line x1={observation.rider_wheel_midpoint[0]} y1={-observation.rider_wheel_midpoint[1]} x2={observation.rider_wheel_midpoint[0]-.24} y2={-observation.rider_wheel_midpoint[1]+.20} stroke="#ffeb82" strokeWidth=".012"/>
        <text x={observation.rider_wheel_midpoint[0]-.27} y={-observation.rider_wheel_midpoint[1]+.23} fontSize=".105" fill="#ffeb82" textAnchor="end" stroke="#0b1722" strokeWidth=".02" paintOrder="stroke">{observationText.rider}</text>
      </g>}
      <line x1={left+.12} x2={left+1.12} y1={top+height-.13} y2={top+height-.13} stroke="#c2d6e0" strokeWidth=".025"/>
      <text x={left+.62} y={top+height-.18} textAnchor="middle" fontSize=".12" fill="#c2d6e0">1 m</text>
    </svg>
    <div style={{display:"flex",flexWrap:"wrap",gap:"5px 16px",fontSize:".85em"}}>
      <span style={{color:colors.rider}}>● → {text.pose}</span><span style={{color:colors.cabinet}}>━ {text.cabinet}</span>
      {rug && <><span style={{color:colors.rug}}>□ {text.calibration}</span><span>{text.stripe}</span></>}
    </div>
    </>}
    {selectedMode === "passability" && (layout.robot_model ? <RobotModelView model={layout.robot_model} lang={lang}/> : <p role="status">{modelLabels[lang].missing}</p>)}
    {selectedMode === "geometry" && <SimplifiedGeometry model={layout.robot_model} lang={lang}/>}
    {selectedMode === "textures" && <ReferenceTexturedModel layout={sourceLayout} lang={lang} embedded showMetrics={showDetails}/>}
    {showDetails && <ReferenceModelDetails layout={sourceLayout} lang={lang}/>}
  </section>;
}

const centimetres = (value: number) => `${(value*100).toFixed(1)} cm`;

export function ReferenceModelDetails({layout, lang, onOpenSource, onHistory, onNavigate}: Readonly<{layout: ReferenceLayout; lang: Language;
  onOpenSource?: (ref: MapReference) => void; onHistory?: (id: string) => void; onNavigate?: () => void}>) {
  const text = labels[lang], supplementText = supplementLabels[lang], observationText = observationLabels[lang];
  const supplement = layout.quest_supplement, observation = layout.camera_verification;
  const texture = supplement?.group_model?.texture;
  const planning = layout.robot_model?.planning_grid;
  const grid = layout.robot_model?.grid;
  const metres = centimetres;
  return <div className={roomStyles.modelDetails}>
    <strong>{text.title}</strong>
    <small className={roomStyles.warning}>{text.estimate}</small>
    {texture && <div className={roomStyles.metric}><strong>{(texture.area_fraction*100).toFixed(1)}%</strong><span>{textureLabels[lang].coverage} · {texture.textured_area_m2.toFixed(1)} / {texture.total_area_m2.toFixed(1)} m²</span>
      <progress aria-label={textureLabels[lang].coverage} value={texture.area_fraction} max={1}/>
      {onOpenSource && texture.depth_supported_area_m2 != null && <small>{textureLabels[lang].supported}: {texture.depth_supported_area_m2.toFixed(1)} m²</small>}
      {onOpenSource && texture.scene_visibility_only_area_m2 != null && <small>{textureLabels[lang].visibility}: {texture.scene_visibility_only_area_m2.toFixed(1)} m²</small>}</div>}
    {planning && grid && <div className={roomStyles.metric}><strong>{planning.estimated_free_cells.toLocaleString(lang)} · {(planning.estimated_free_cells * grid.cell_m ** 2).toLocaleString(lang, {maximumFractionDigits:2})} m²</strong><span>{robotModelLabels[lang].ready} · {translate(lang)("mapCellFree")}</span>
      <small>{translate(lang)("mapCellOccupied")}: {planning.occupied_cells.toLocaleString(lang)} · {translate(lang)("mapCellUnknown")}: {planning.unknown_cells.toLocaleString(lang)} · {(grid.cell_m*100).toFixed(0)} cm</small>
      {onNavigate && <button onClick={onNavigate}>{translate(lang)("workspaceNavigation")}</button>}</div>}
    {onOpenSource && <div className={roomStyles.meta}><strong>{modelLabels[lang].sources}</strong>
      {[{label:"Meta Quest 3", ref:layout.quest},{label:"Xiaomi H40", ref:layout.h40}].map(({label,ref}) => <button key={ref.sha256} onClick={() => onOpenSource(ref)} title={`${ref.map_id} / ${ref.revision}`}>{label} · {ref.revision}</button>)}
      {supplement && onHistory && <button onClick={() => onHistory(supplement.operation_id)}>{translate(lang)("workspaceReconstructions")}</button>}
    </div>}
    {supplement && <details data-quest-supplement>
      <summary style={{color:"#69bfff"}}>{supplementText.layer}</summary>
      <div className={roomStyles.meta}>
      <span>{supplementText.note}</span>
      <span>{supplementText.floor}: {metres(supplement.fit.floor_rmse_m)} / {metres(supplement.fit.floor_max_m)} · {supplementText.orthogonal}: {metres(supplement.fit.orthogonal_floor_rmse_m)}</span>
      <span>{supplementText.check}: {metres(supplement.fit.door_check_max_m)} / {metres(supplement.fit.window_check_max_m)} / {metres(supplement.fit.ceiling_check_max_m)}</span>
      <span>{supplementText.continuation}: {(supplement.fit.continuation_rmse_m*1000).toFixed(2)} mm, {supplement.fit.continuation_polygon_count}</span>
      {supplement.group_model && <small>{supplementText.detail}: {supplement.group_model.colored_vertices.toLocaleString(lang)}</small>}
      </div>
    </details>}
    {observation && <details data-camera-verification>
      <summary style={{color:"#ffeb82"}}>{observationText.title}</summary>
      <div className={roomStyles.meta}>
      <small>{new Date(observation.captured_at).toLocaleString(lang)}</small>
      <span>{observationText.rider} · {observationText.stripe}</span>
      <span>{observationText.source} {observation.xiaomi_holdout_matched}/{observation.xiaomi_holdout_total} · {observationText.camera}</span>
      <span>{observationText.gap} {metres(observation.rider_reference_gap_m)} · {observationText.pick} {metres(observation.rider_pixel_pick_sensitivity_m)} · {observationText.floor} {metres(observation.floor_check_error_m)}</span>
      <span>{observationText.loona}</span>
      </div>
    </details>}
    <details><summary>{text.details}</summary>
      <small>{text.plane}: {metres(layout.fit.plane_holdout_rmse_m)} · {text.lateral}: {metres(layout.fit.lateral_estimate_difference_m)} · {text.h40}: {metres(layout.fit.h40_bbox_rmse_m)} · {text.overlap}: {(layout.fit.h40_room_iou*100).toFixed(1)}% · {text.local} {layout.profile_revision}</small>
    </details>
  </div>;
}
