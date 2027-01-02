import { createContext, useContext, useEffect, useRef, useState } from "react";
import { api, type Transport } from "./stream";
import { type Translate } from "./messages";
import styles from "./vision.module.css";

type Location = {id: string; name: string; is_default?: boolean};
type Level = Location & {rooms: Location[]};
type Building = Location & {levels: Level[]};
export type LocationCatalogue = {buildings: Building[]};
type Catalogue = LocationCatalogue;
export type LocationValue = {building: string; level: string; room: string};
const empty: Catalogue = {buildings: []};
const Context = createContext({catalogue: empty, failed: false, ready: false, refresh: () => {},
  save: async (_expected: Catalogue, _updated: Catalogue): Promise<Catalogue | null> => null});

export function LocationProvider({request, children, roomCatalogue}: Readonly<{request: Transport["request"]; children: React.ReactNode; roomCatalogue?: LocationCatalogue}>) {
  const [catalogue, setCatalogue] = useState<Catalogue>(empty);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const catalogueVersion = useRef(0);
  useEffect(() => {
    if (roomCatalogue) {catalogueVersion.current++; setCatalogue(roomCatalogue); setReady(true); setFailed(false);}
  }, [roomCatalogue]);
  useEffect(() => {
    const controller = new AbortController();
    const version = catalogueVersion.current;
    setReady(false);
    request<Catalogue>(api + "/locations", {cache: "no-store", signal: controller.signal})
      .then(value => {if (!controller.signal.aborted && version === catalogueVersion.current) {setCatalogue(value); setFailed(false); setReady(true);}})
      .catch(() => {if (!controller.signal.aborted && version === catalogueVersion.current) setFailed(true);});
    return () => controller.abort();
  }, [request, epoch]);
  async function save(expected: Catalogue, updated: Catalogue) {
    try {
      const result = await request<Catalogue>(api + "/locations", {
        method: "PUT", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({expected, updated}), signal: AbortSignal.timeout(10000),
      });
      catalogueVersion.current++; setCatalogue(result); setFailed(false); setReady(true); return result;
    } catch {setFailed(true); return null;}
  }
  return <Context.Provider value={{catalogue, failed, ready, refresh: () => {setReady(false); setEpoch(value => value + 1);}, save}}>{children}</Context.Provider>;
}

function LocationSelect({label, options, value, onChange, disabled, blank}: Readonly<{
  label: string; options: Location[]; value: string; onChange: (value: string) => void; disabled?: boolean; blank: string;
}>) {
  return <label>{label} <select aria-label={label} value={value} disabled={disabled} onChange={event => onChange(event.target.value)}>
    <option value="">{blank}</option>
    {value && !options.some(item => item.id === value) && <option value={value}>{value}</option>}
    {options.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
  </select></label>;
}

export function useLocationNames() {
  const {catalogue} = useContext(Context);
  return (buildingId?: string | null, levelId?: string | null, roomId?: string | null) => {
    const building = catalogue.buildings.find(item => item.id === buildingId);
    const level = building?.levels.find(item => item.id === levelId);
    const room = level?.rooms.find(item => item.id === roomId);
    return [building?.name ?? buildingId, level?.name ?? levelId, room?.name ?? roomId].filter(Boolean).join(" / ");
  };
}

export function LocationFields({value, onChange, onDefault, t, room = true, disabled = false, levelLabel, autoDefault = false}: Readonly<{
  value: LocationValue; onChange: (value: LocationValue) => void; t: Translate;
  room?: boolean; disabled?: boolean; levelLabel?: string; autoDefault?: boolean; onDefault?: (value: LocationValue) => void;
}>) {
  const {catalogue, failed} = useContext(Context);
  const initialized = useRef(false);
  useEffect(() => {
    if (disabled || !autoDefault || initialized.current || !catalogue.buildings.length) return;
    initialized.current = true;
    if (value.building || value.level || value.room) return;
    const building = catalogue.buildings.find(item => item.is_default);
    const level = building?.levels.find(item => item.is_default);
    const selectedRoom = room ? level?.rooms.find(item => item.is_default) : undefined;
    if (building) (onDefault ?? onChange)({building: building.id, level: level?.id ?? "", room: selectedRoom?.id ?? ""});
  }, [autoDefault, catalogue, disabled, onChange, onDefault, room, value]);
  const levels = catalogue.buildings.find(item => item.id === value.building)?.levels ?? [];
  const rooms = levels.find(item => item.id === value.level)?.rooms ?? [];
  return <>
    <LocationSelect label={t("objectBuilding")} options={catalogue.buildings} value={value.building}
      onChange={building => onChange({building, level: "", room: ""})} disabled={disabled} blank={t("locationSelect")}/>
    <LocationSelect label={levelLabel ?? t("objectLevel")} options={levels} value={value.level}
      onChange={level => onChange({...value, level, room: ""})} disabled={disabled || !value.building} blank={t("locationSelect")}/>
    {room && <LocationSelect label={t("objectRoom")} options={rooms} value={value.room}
      onChange={room => onChange({...value, room})} disabled={disabled || !value.level} blank={t("locationSelect")}/>}
    {failed && <p role="status">{t("locationError")}</p>}
  </>;
}

function NameList<T extends Location>({items, label, selected, select, update, create, removable, t, busy}: Readonly<{
  items: T[]; label: string; selected: string; select: (id: string) => void;
  update: (items: T[]) => void; create: (name: string) => T;
  removable: (item: T) => boolean; t: Translate; busy: boolean;
}>) {
  const [name, setName] = useState("");
  const item = items.find(row => row.id === selected);
  const [rename, setRename] = useState("");
  useEffect(() => setRename(item?.name ?? ""), [item]);
  return <section className={styles.scanSource}>
    <h3>{label}</h3>
    <LocationSelect label={label} options={items} value={selected} onChange={select} disabled={busy} blank={t("locationSelect")}/>
    <div className={styles.scanActions}>
      <label>{t("locationName")} <input value={name} maxLength={128} disabled={busy} onChange={event => setName(event.target.value)}/></label>
      <button disabled={busy || !name.trim()} onClick={() => {
        const next = create(name.trim());
        update([...items, next]); select(next.id); setName("");
      }}>{t("locationAdd")}</button>
    </div>
    {item && <div className={styles.scanActions}>
      <label><input type="checkbox" checked={!!item.is_default} disabled={busy} onChange={event => update(items.map(row => ({...row, is_default: row.id === item.id && event.target.checked})))}/>{t("locationDefault")}</label>
      <label>{t("locationRename")} <input value={rename} maxLength={128} disabled={busy} onChange={event => setRename(event.target.value)}/></label>
      <button disabled={busy || !rename.trim() || rename.trim() === item.name} onClick={() =>
        update(items.map(row => row.id === item.id ? {...row, name: rename.trim()} : row))}>{t("locationRename")}</button>
      <button disabled={busy || !removable(item)} onClick={() => {
        if (window.confirm(t("locationRemoveConfirm"))) {update(items.filter(row => row.id !== item.id)); select("");}
      }}>{t("locationRemove")}</button>
    </div>}
  </section>;
}

export function LocationManager({uuid, t, onDirty}: Readonly<{uuid: Transport["uuid"]; t: Translate; onDirty: (dirty: boolean) => void}>) {
  const {catalogue, failed, ready, save, refresh} = useContext(Context);
  const [draft, setDraft] = useState<Catalogue>(catalogue);
  const [base, setBase] = useState<Catalogue>(catalogue);
  const [buildingId, setBuilding] = useState("");
  const [levelId, setLevel] = useState("");
  const [roomId, setRoom] = useState("");
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const building = draft.buildings.find(item => item.id === buildingId);
  const level = building?.levels.find(item => item.id === levelId);
  const changed = JSON.stringify(draft) !== JSON.stringify(base);
  const locked = busy || !ready;
  useEffect(() => {if (!changed && !busy) {setDraft(catalogue); setBase(catalogue);}}, [catalogue, changed, busy]);
  useEffect(() => {onDirty(changed); return () => onDirty(false);}, [changed, onDirty]);
  useEffect(() => {
    if (!changed) return;
    const before = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", before);
    return () => window.removeEventListener("beforeunload", before);
  }, [changed]);
  function buildings(items: Building[]) {setDraft({buildings: items}); setSaved(false);}
  function levels(items: Level[]) {buildings(draft.buildings.map(item => item.id === buildingId ? {...item, levels: items} : item));}
  function rooms(items: Location[]) {if (building) levels(building.levels.map(item => item.id === levelId ? {...item, rooms: items} : item));}
  return <div className={styles.scanPane}>
    <p>{t("locationHelp")}</p>
    <NameList items={draft.buildings} label={t("objectBuilding")} selected={buildingId}
      select={id => {setBuilding(id); setLevel(""); setRoom("");}} update={buildings}
      create={name => ({id: uuid(), name, levels: []})} removable={item => !item.levels.length} t={t} busy={locked}/>
    {building && <NameList key={buildingId} items={building.levels} label={t("objectLevel")} selected={levelId}
      select={id => {setLevel(id); setRoom("");}} update={levels}
      create={name => ({id: uuid(), name, rooms: []})} removable={item => !item.rooms.length} t={t} busy={locked}/>}
    {level && <NameList key={levelId} items={level.rooms} label={t("objectRoom")} selected={roomId}
      select={setRoom} update={rooms} create={name => ({id: uuid(), name})} removable={() => true} t={t} busy={locked}/>}
    <div className={styles.scanActions}>
      <button disabled={locked || !changed} onClick={async () => {
        setBusy(true);
        const result = await save(base, draft);
        if (result) {setBase(result); setDraft(result);}
        setSaved(!!result); setBusy(false);
      }}>{t("locationSave")}</button>
      <button disabled={busy} onClick={() => {
        if (changed && !window.confirm(t("objectDraft"))) return;
        setDraft(catalogue); setBase(catalogue); setSaved(false); refresh();
      }}>{t("retry")}</button>
    </div>
    {saved && <p role="status">{t("locationSaved")}</p>}
    {failed && <p role="alert">{t("locationError")}</p>}
  </div>;
}
