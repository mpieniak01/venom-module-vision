import { useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import { type Translate } from "./messages";
import styles from "./vision.module.css";
import { LocationFields, useLocationNames } from "./spatial-locations";

const path = api + "/spaces";
const maxFile = 256 * 1024;
const identifier = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/;
const digest = /^[a-f0-9]{64}$/;
type Request = Transport["request"];
type MapRef = { map_id: string; revision: string; sha256: string };
type MapSummary = MapRef & { building?: string | null; level?: string | null; status: string; frame: { id: string; unit: string; handedness: string; axes: string[] } };
type RegistrationStatus = "registered" | "pending" | "invalid";
type Member = {
  reference: MapRef; frame_id: string; basis: string; layer_count: number;
  status: RegistrationStatus | "reference"; reason: string; vertical_reference: "native";
  registration_id: string | null; registration_sha256: string | null;
};
type RegistrationSummary = {
  registration_id: string; sha256: string; source: MapRef; target: MapRef;
  status: RegistrationStatus; reason: string;
};
type Residuals = { median_m: number; max_m: number; residuals_m: number[] };
type RegistrationDetail = {
  registration_id: string; sha256: string;
  record: {
    status: RegistrationStatus; reason: string; source_basis: string; target_basis: string;
    submission: { schema_version: 1; building_id: string; level_id: string; origin: "fixture" | "measured";
      evidence_sha256: string; qualification: { minimum_xy_m: number[]; maximum_xy_m: number[]; error_bound_m: number } | null;
    };
    result: { source: MapRef; target: MapRef; method: string; status: string; reason: string;
      scale: number | null; translation_m: number[] | null; rotation: number[][] | null; fit: Residuals | null; check: Residuals | null; };
  };
};
type SpaceRequest = {
  schema_version: 1; space_id: string; revision: string; previous_revision: string | null;
  created_ms: number; building_id: string; level_id: string; target: MapRef; registrations: string[];
};
type Space = {
  sha256: string; record: { request: SpaceRequest; target_basis: string; status: "qualified" | "pending"; members: Member[] };
};
type Observation = {
  space_id: string; space_revision: string; space_sha256: string; source_map: MapRef; observation_sha256: string;
  status: "qualified" | "unknown"; reason: string; minimum_xy_m: number[] | null; maximum_xy_m: number[] | null;
  position_error_bound_m: number | null; registration_sha256: string | null;
};
type Catalogue = { spaces: Space[]; registrations: RegistrationSummary[]; targets: MapSummary[] };
const isId = (value: unknown) => typeof value === "string" && identifier.test(value);
const isDigest = (value: unknown) => typeof value === "string" && digest.test(value);
const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value);
const pair = (value: unknown): value is number[] => Array.isArray(value) && value.length === 2 && value.every(finite);
const mapKey = (ref: MapRef) => JSON.stringify([ref.map_id, ref.revision, ref.sha256]);
const asRef = ({map_id, revision, sha256}: MapRef): MapRef => ({map_id, revision, sha256});
const validRef = (ref: MapRef) => Boolean(ref && isId(ref.map_id) && isId(ref.revision) && isDigest(ref.sha256));
const sameRef = (a: MapRef, b: MapRef) => mapKey(a) === mapKey(b);
const mapName = (ref: MapRef) => ref.map_id + " / " + ref.revision;
const registrationStates = ["registered", "pending", "invalid"];
const validMember = (member: Member) => member && validRef(member.reference) && isId(member.frame_id)
  && ["right_forward_up", "right_up_back", "column_row", "unknown"].includes(member.basis)
  && ["reference", ...registrationStates].includes(member.status) && typeof member.reason === "string"
  && Number.isInteger(member.layer_count) && member.layer_count >= 1 && member.layer_count <= 512
  && member.vertical_reference === "native" && (member.status === "reference"
    ? member.registration_id === null && member.registration_sha256 === null
    : isDigest(member.registration_id) && isDigest(member.registration_sha256));
const validRegistration = (item: RegistrationSummary) => item && isDigest(item.registration_id) && isDigest(item.sha256)
  && validRef(item.source) && validRef(item.target) && registrationStates.includes(item.status)
  && typeof item.reason === "string";
function sameSpaceRequest(a: SpaceRequest, b: SpaceRequest) {
  return a.schema_version === b.schema_version && a.space_id === b.space_id && a.revision === b.revision
    && a.previous_revision === b.previous_revision && a.created_ms === b.created_ms
    && a.building_id === b.building_id && a.level_id === b.level_id && sameRef(a.target, b.target)
    && a.registrations.length === b.registrations.length
    && a.registrations.every((registration, index) => registration === b.registrations[index]);
}
function validSpace(item: Space) {
  const record = item?.record;
  const req = record?.request;
  if (!req || !isDigest(item.sha256) || req.schema_version !== 1 || !isId(req.space_id) || !isId(req.revision)
    || !isId(req.building_id) || !isId(req.level_id) || (req.previous_revision !== null && !isId(req.previous_revision))
    || req.previous_revision === req.revision || !Number.isSafeInteger(req.created_ms) || req.created_ms < 0
    || !validRef(req.target) || !["right_forward_up", "right_up_back"].includes(record.target_basis)
    || !Array.isArray(req.registrations) || req.registrations.length > 32 || !req.registrations.every(isDigest)
    || new Set(req.registrations).size !== req.registrations.length || !Array.isArray(record.members)
    || record.members.length !== req.registrations.length + 1 || !record.members.every(validMember)) return false;
  const [reference, ...members] = record.members;
  return reference.status === "reference" && reference.basis === record.target_basis && sameRef(reference.reference, req.target)
    && new Set(record.members.map(member => member.reference.map_id)).size === record.members.length
    && members.every((member, index) => member.registration_id === req.registrations[index])
    && record.status === (members.every(member => member.status === "registered") ? "qualified" : "pending");
}
function validDetail(item: RegistrationDetail): boolean {
  const record = item?.record;
  const submission = record?.submission;
  const result = record?.result;
  const residuals = (value: Residuals | null) => value === null || (value && finite(value.median_m)
    && finite(value.max_m) && Array.isArray(value.residuals_m) && value.residuals_m.length <= 128 && value.residuals_m.every(finite));
  const q = submission?.qualification;
  return Boolean(record && submission && result && validRegistration({ registration_id: item.registration_id, sha256: item.sha256,
    source: result.source, target: result.target, status: record.status, reason: record.reason })
    && submission.schema_version === 1 && isId(submission.building_id) && isId(submission.level_id)
    && ["fixture", "measured"].includes(submission.origin) && isDigest(submission.evidence_sha256)
    && (q === null || (q && pair(q.minimum_xy_m) && pair(q.maximum_xy_m) && finite(q.error_bound_m) && q.error_bound_m > 0))
    && ["se2", "sim2_diagnostic"].includes(result.method) && typeof result.reason === "string" && typeof result.status === "string"
    && (result.scale === null || finite(result.scale)) && (result.translation_m === null || pair(result.translation_m))
    && (result.rotation === null || (Array.isArray(result.rotation) && result.rotation.length === 2 && result.rotation.every(pair)))
    && residuals(result.fit) && residuals(result.check));
}
function validObservation(value: Observation, space: Space) {
  const req = space.record.request;
  if (!value || value.space_sha256 !== space.sha256 || value.space_id !== req.space_id || value.space_revision !== req.revision
    || !validRef(value.source_map) || !isDigest(value.observation_sha256) || typeof value.reason !== "string"
    || !["qualified", "unknown"].includes(value.status)) return false;
  const member = space.record.members.find(item => sameRef(item.reference, value.source_map));
  if (value.status === "unknown") return value.minimum_xy_m === null && value.maximum_xy_m === null
    && value.position_error_bound_m === null && value.registration_sha256 === null;
  return Boolean(member && ["registered", "reference"].includes(member.status) &&
    value.registration_sha256 === member.registration_sha256 && pair(value.minimum_xy_m) && pair(value.maximum_xy_m)
    && value.minimum_xy_m.every((min, index) => min <= value.maximum_xy_m![index])
    && finite(value.position_error_bound_m) && value.position_error_bound_m! > 0);
}
function suitableTarget(item: MapSummary) {
  return validRef(item) && item.status === "validated" && item.frame?.unit === "m" && item.frame.handedness === "right"
    && ["right,forward,up", "right,up,back"].includes(item.frame.axes?.join(","));
}
const read = (signal: AbortSignal): RequestInit => ({ method: "GET", signal, cache: "no-store", redirect: "error" });
const post = (body: BodyInit, signal: AbortSignal): RequestInit => ({ method: "POST", body,
  signal, redirect: "error", headers: { "Content-Type": "application/json" } });
const spaceKey = (space: Space) => JSON.stringify([space.record.request.space_id, space.record.request.revision, space.sha256]);
const registrationPath = path + "/registrations";

const labels = {
  reference: "spaceReference", registered: "spaceRegistered", qualified: "spaceQualified",
  pending: "mapPending", invalid: "mapInvalid", unknown: "mapCellUnknown",
} as const;
const stateLabel = (t: Translate, status: keyof typeof labels) => t(labels[status]);
const fileOk = (file?: File) => Boolean(file && file.size > 0 && file.size <= maxFile);

function Reference({ value, t, onOpenMap }: Readonly<{value: MapRef; t: Translate; onOpenMap: (ref: MapRef) => void}>) {
  return <div className={styles.mapDetails}>
    <span><b>{mapName(value)}</b></span><span>SHA-256 {value.sha256}</span>
    <button onClick={() => onOpenMap(value)}>{t("spaceOpenSource")}</button>
  </div>;
}

function JsonDownload({ value, filename, t }: Readonly<{value: object; filename: string; t: Translate}>) {
  const [file, setFile] = useState<{value: object; url: string}>();
  useEffect(() => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: "application/json"}));
    setFile({value, url});
    return () => URL.revokeObjectURL(url);
  }, [value]);
  return file?.value === value ? <a className={styles.registrationDownload} href={file.url} download={filename}>{t("registrationDownload")}</a> : null;
}

function RegistrationView({ detail, t, onOpenMap }: Readonly<{detail: RegistrationDetail; t: Translate; onOpenMap: (ref: MapRef) => void}>) {
  const {record} = detail;
  const result = record.result;
  return <section className={styles.scanSource} data-space-registration={record.status}>
    <h3>{t("registrationResult")}</h3>
    <p>{stateLabel(t, record.status)} · {record.reason} · {result.method} / {result.reason}</p>
    <p>{t("spaceScope")} {record.submission.building_id} / {record.submission.level_id} · {record.submission.origin}</p>
    <p>{t("spaceEvidence")} SHA-256 {record.submission.evidence_sha256}</p>
    <p>{t("spaceRegistrationId")} {detail.registration_id}</p>
    <p>SHA-256 {detail.sha256}</p>
    <JsonDownload value={detail} filename={"registration-" + detail.registration_id + ".json"} t={t}/>
    <div><b>{t("mapSource")}</b><Reference value={result.source} t={t} onOpenMap={onOpenMap}/></div>
    <div><b>{t("spaceTarget")}</b><Reference value={result.target} t={t} onOpenMap={onOpenMap}/></div>
    <p>{t("mapAxes")} {record.source_basis} → {record.target_basis}</p>
    <h3>{t("registrationTransform")}</h3>
    <pre>{JSON.stringify({rotation: result.rotation, translation_m: result.translation_m, scale: result.scale}, null, 2)}</pre>
    <h3>{t("registrationDiagnostics")}</h3>
    <pre>{JSON.stringify({fit: result.fit, check: result.check}, null, 2)}</pre>
    <h3>{t("spaceQualifiedArea")}</h3>
    {record.submission.qualification ? <pre>{JSON.stringify(record.submission.qualification, null, 2)}</pre> : <p>{t("mapCellUnknown")}</p>}
  </section>;
}

function ObservationView({ space, t }: Readonly<{space: Space; t: Translate}>) {
  const [value, setValue] = useState<Observation>();
  const [failed, setFailed] = useState(false);
  const sequence = useRef(0);
  useEffect(() => () => { sequence.current += 1; }, []);
  async function load(file?: File) {
    const attempt = ++sequence.current;
    setFailed(false);
    setValue(undefined);
    try {
      if (!fileOk(file) || !file) throw new Error("invalid file");
      const observation = JSON.parse(await file.text()) as Observation;
      if (!validObservation(observation, space)) throw new Error("invalid observation");
      if (sequence.current === attempt) setValue(observation);
    } catch { if (sequence.current === attempt) setFailed(true); }
  }
  return <section className={styles.scanSource}>
    <h3>{t("spaceObservationTitle")}</h3>
    <p>{t("spaceObservationHelp")}</p>
    <label className={styles.scanFile}>{t("spaceObservationFile")}
      <input type="file" accept=".json,application/json" onChange={event => void load(event.target.files?.[0])}/>
    </label>
    {failed && <p role="alert">{t("spaceObservationError")}</p>}
    {value && <div data-space-observation={value.status}>
      <p>{t("spaceOfflineResult")} · {stateLabel(t, value.status)} · {value.reason}</p>
      <p>{mapName(value.source_map)} · SHA-256 {value.source_map.sha256}</p>
      <p>{t("spaceEvidence")} SHA-256 {value.observation_sha256}</p>
      {value.status === "qualified" && <pre>{JSON.stringify({
        minimum_xy_m: value.minimum_xy_m, maximum_xy_m: value.maximum_xy_m,
        position_error_bound_m: value.position_error_bound_m,
      }, null, 2)}</pre>}
    </div>}
  </section>;
}

function RevisionEditor({ catalogue, busy, onSave, t }: Readonly<{catalogue: Catalogue; busy: boolean;
  onSave: (request: SpaceRequest) => void; t: Translate}>) {
  const [spaceId, setSpaceId] = useState("");
  const [revision, setRevision] = useState("");
  const [building, setBuilding] = useState("");
  const [level, setLevel] = useState("");
  const [previous, setPrevious] = useState("");
  const [targetKey, setTargetKey] = useState("");
  const [checked, setChecked] = useState<string[]>([]);
  const lastSubmission = useRef<{key: string; createdMs: number} | null>(null);
  const target = catalogue.targets.find(item => mapKey(item) === targetKey);
  const earlier = catalogue.spaces.filter(item => item.record.request.space_id === spaceId
    && item.record.request.building_id === building && item.record.request.level_id === level && item.record.request.revision !== revision);
  const options = target ? catalogue.registrations.filter(item => sameRef(item.target, target)) : [];
  const selected = options.filter(item => checked.includes(item.registration_id));
  const differentSources = new Set(selected.map(item => item.source.map_id)).size === selected.length;
  const valid = [spaceId, revision, building, level].every(isId) && target && (!target.building || target.building === building) && (!target.level || target.level === level) && differentSources && selected.length <= 32;
  function save() {
    if (!valid || !target) return;
    const input = {schema_version: 1 as const, space_id: spaceId, revision, previous_revision:
      earlier.some(item => item.record.request.revision === previous) ? previous : null,
      building_id: building, level_id: level, target: asRef(target), registrations: selected.map(item => item.registration_id)};
    const key = JSON.stringify(input);
    if (lastSubmission.current?.key !== key) lastSubmission.current = {key, createdMs: Date.now()};
    onSave({...input, created_ms: lastSubmission.current.createdMs});
  }
  return <section className={styles.scanSource}>
    <h3>{t("spaceNewRevision")}</h3>
    <p>{t("spaceNewHelp")}</p>
    <label>{t("spaceId")} <input value={spaceId} maxLength={128} disabled={busy} onChange={event => setSpaceId(event.target.value)}/></label>
    <label>{t("mapRevision")} <input value={revision} maxLength={128} disabled={busy} onChange={event => setRevision(event.target.value)}/></label>
    <LocationFields autoDefault t={t} room={false} levelLabel={t("spaceLevel")} disabled={busy}
      value={{building, level, room: ""}} onChange={value => {setBuilding(value.building); setLevel(value.level);}}/>
    <label>{t("spacePrevious")}
      <select aria-label={t("spacePrevious")} value={earlier.some(item => item.record.request.revision === previous) ? previous : ""} disabled={busy} onChange={event => setPrevious(event.target.value)}>
        <option value="">{t("spaceNoPrevious")}</option>
        {earlier.map(item => <option key={spaceKey(item)} value={item.record.request.revision}>{item.record.request.revision}</option>)}
      </select>
    </label>
    <label>{t("spaceTarget")}
      <select aria-label={t("spaceTarget")} value={target ? targetKey : ""} disabled={busy} onChange={event => {
        const next = catalogue.targets.find(item => mapKey(item) === event.target.value);
        if (next?.building) setBuilding(next.building);
        if (next?.level) setLevel(next.level);
        setTargetKey(event.target.value); setChecked([]);
      }}>
        <option value="">{t("spaceSelectTarget")}</option>
        {catalogue.targets.map(item => <option key={mapKey(item)} value={mapKey(item)}>{mapName(item)} · {item.sha256.slice(0, 12)}</option>)}
      </select>
    </label>
    {target && <p>SHA-256 {target.sha256}</p>}
    {target && <fieldset className={styles.scanChoices} disabled={busy}>
      <legend>{t("spaceRegistrationList")}</legend>
      {!options.length && <span>{t("spaceNoRegistrations")}</span>}
      {options.map(item => <label key={item.registration_id}>
        <input type="checkbox" checked={checked.includes(item.registration_id)}
          onChange={event => setChecked(current => event.target.checked
            ? [...current.filter(id => !options.some(other => other.registration_id === id && other.source.map_id === item.source.map_id)), item.registration_id]
            : current.filter(id => id !== item.registration_id))}/>
        {mapName(item.source)} · {stateLabel(t, item.status)} · {item.registration_id.slice(0, 12)}
      </label>)}
    </fieldset>}
    <button disabled={busy || !valid} onClick={save}>{t("spaceSaveRevision")}</button>
  </section>;
}

export function SpatialSpaces({request, t, onOpenMap}: Readonly<{request: Request; t: Translate; onOpenMap: (ref: MapRef) => void}>) {
  const locationName = useLocationNames();
  const [catalogueData, setCatalogueData] = useState<{request: Request; value: Catalogue}>();
  const [detailData, setDetailData] = useState<{request: Request; value: RegistrationDetail}>();
  const [selected, setSelected] = useState("");
  const [file, setFile] = useState<File>();
  const [error, setError] = useState<Parameters<Translate>[0]>();
  const [busy, setBusy] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const controller = useRef<AbortController | null>(null);
  const catalogue = catalogueData?.request === request ? catalogueData.value : undefined;
  const detail = detailData?.request === request ? detailData.value : undefined;
  const current = catalogue?.spaces.find(space => spaceKey(space) === selected) ?? catalogue?.spaces[0];
  const operation = useRef(0);
  useEffect(() => {
    const readController = new AbortController();
    controller.current = readController;
    const generation = ++operation.current;
    setBusy(true); setError(undefined);
    Promise.all([
      request<{spaces: Space[]}>(path, read(readController.signal)),
      request<{registrations: RegistrationSummary[]}>(registrationPath, read(readController.signal)),
      request<{maps: MapSummary[]}>(api + "/maps", read(readController.signal)),
    ]).then(([spaces, registrations, maps]) => {
      if (!Array.isArray(spaces.spaces) || !spaces.spaces.every(validSpace)
        || !Array.isArray(registrations.registrations) || !registrations.registrations.every(validRegistration)
        || !Array.isArray(maps.maps)) throw new Error("invalid catalogue");
      if (operation.current === generation) setCatalogueData({request, value: {
        spaces: spaces.spaces, registrations: registrations.registrations, targets: maps.maps.filter(suitableTarget),
      }});
    }).catch(() => { if (operation.current === generation) { setCatalogueData(undefined); setError("spaceReadError"); } })
      .finally(() => { if (operation.current === generation) { controller.current = null; setBusy(false); } });
    return () => { operation.current += 1; controller.current?.abort(); controller.current = null; };
  }, [request, attempt]);
  async function perform<T>(action: (signal: AbortSignal) => Promise<T>, accept: (result: T) => void, refresh = false) {
    if (controller.current) return;
    const active = new AbortController();
    controller.current = active;
    const generation = ++operation.current;
    setBusy(true); setError(undefined);
    try {
      const result = await action(active.signal);
      if (operation.current !== generation) return;
      accept(result);
      if (refresh) setAttempt(value => value + 1);
    } catch {
      if (operation.current === generation) setError("spaceActionError");
    } finally {
      if (operation.current === generation) { controller.current = null; setBusy(false); }
    }
  }
  function showRegistration(summary: RegistrationSummary) {
    setDetailData(undefined);
    void perform(signal => request<RegistrationDetail>(registrationPath + "/" + encodeURIComponent(summary.registration_id), read(signal)), result => {
      if (!validDetail(result) || result.registration_id !== summary.registration_id || result.sha256 !== summary.sha256) throw new Error("registration reference");
      setDetailData({request, value: result});
    });
  }
  function saveRegistration() {
    if (!fileOk(file) || !file) { setError("spaceFileError"); return; }
    void perform(signal => request<RegistrationDetail>(registrationPath, post(file, signal)), result => {
      if (!validDetail(result)) throw new Error("registration result");
      setDetailData({request, value: result});
    }, true);
  }
  function saveSpace(value: SpaceRequest) {
    void perform(signal => request<Space>(path, post(JSON.stringify(value), signal)), result => {
      if (!validSpace(result) || !sameSpaceRequest(result.record.request, value)) throw new Error("space revision");
      setSelected(spaceKey(result));
    }, true);
  }
  return <section className={styles.scanPane}>
    <p>{t("spaceIntro")}</p>
    <button disabled={busy} onClick={() => setAttempt(value => value + 1)}>{t("spaceRefresh")}</button>
    {busy && <p role="status">{t("scanBusy")}</p>}
    {error && <p role="alert">{t(error)}</p>}
    {catalogue && <>
      <section className={styles.scanSource}>
        <h3>{t("spaceSaved")}</h3>
        {!current ? <p>{t("spaceEmpty")}</p> : <>
          <label>{t("spaceChoose")}
            <select aria-label={t("spaceChoose")} value={spaceKey(current)} disabled={busy} onChange={event => setSelected(event.target.value)}>
              {catalogue.spaces.map(item => <option key={spaceKey(item)} value={spaceKey(item)}>
                {item.record.request.space_id} / {item.record.request.revision} · {stateLabel(t, item.record.status)}
              </option>)}
            </select>
          </label>
          <div data-space-status={current.record.status}>
            <p>{stateLabel(t, current.record.status)} · {locationName(current.record.request.building_id, current.record.request.level_id)}</p>
            <p>SHA-256 {current.sha256}</p>
            <JsonDownload value={current} filename={"space-" + current.sha256 + ".json"} t={t}/>
            {current.record.request.previous_revision && <p>{t("spacePrevious")} {current.record.request.previous_revision}</p>}
            <p>{t("spaceNativeVertical")}</p>
          </div>
          {current.record.members.map(member => <section key={mapKey(member.reference)} className={styles.scanSource} data-space-member={member.status}>
            <Reference value={member.reference} t={t} onOpenMap={onOpenMap}/>
            <p>{stateLabel(t, member.status)} · {member.reason}</p>
            <p>{t("mapFrame")} {member.frame_id} · {member.basis} · {t("scanInputLayers")} {member.layer_count}</p>
            {member.registration_id && <button disabled={busy} onClick={() => {
              const summary = catalogue.registrations.find(item => item.registration_id === member.registration_id && item.sha256 === member.registration_sha256);
              if (summary) showRegistration(summary); else setError("spaceReadError");
            }}>{t("spaceInspectRegistration")}</button>}
          </section>)}
          <ObservationView key={current.sha256} space={current} t={t}/>
        </>}
      </section>
      <section className={styles.scanSource}>
        <h3>{t("spaceRegistrationList")}</h3>
        {!catalogue.registrations.length && <p>{t("spaceNoRegistrations")}</p>}
        {catalogue.registrations.map(item => <div key={item.registration_id} className={styles.scanSource}>
          <p>{mapName(item.source)} → {mapName(item.target)}</p>
          <p>{stateLabel(t, item.status)} · {item.reason}</p>
          <button disabled={busy} onClick={() => showRegistration(item)}>{t("spaceInspectRegistration")}</button>
        </div>)}
        <p>{t("spaceRegistrationHelp")}</p>
        <label className={styles.scanFile}>{t("spaceRegistrationFile")}
          <input type="file" accept=".json,application/json" disabled={busy} onChange={event => setFile(event.target.files?.[0])}/>
        </label>
        <button disabled={busy || !file} onClick={saveRegistration}>{t("spaceSaveRegistration")}</button>
      </section>
      {detail && <RegistrationView detail={detail} t={t} onOpenMap={onOpenMap}/>}
      <RevisionEditor catalogue={catalogue} busy={busy} t={t} onSave={saveSpace}/>
    </>}
  </section>;
}
