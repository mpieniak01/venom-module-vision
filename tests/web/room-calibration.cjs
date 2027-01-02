/* Local wizard exercise using only mock frames and measurements. */
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII=";
const points = { A:[12,24], B:[60,14], C:[94,60], D:[28,90], E:[32,35], F:[80,20], G:[50,60], H:[20,80] };
const corners = { A:points.A, B:points.B, C:points.C, D:points.D };
const cabinetCorners = { CA:[10,90], CB:[90,90], CC:[90,10], CD:[10,10] };
const template = {
  id: "salon-natural-v1", label: "Salon · dywan i szafka", rectangle_mode:true, planes: [{ id: "floor", label: "Dywan", landmarks: [...Object.keys(corners).map(id => ({ id, label: `Punkt ${id}`, role:"fit" })), ...["E","G"].map(id => ({ id, label: `Punkt ${id}`, role:"check" }))] }, { id:"cabinet", label:"Szafka", landmarks:Object.keys(cabinetCorners).map(id => ({ id, label:id, role:"fit" })) }],
  measurements: [{ id:"AB", label:"Szerokość", plane_id:"floor" }, { id:"AD", label:"Długość", plane_id:"floor" }, { id:"EG", label:"Odcinek kontrolny", plane_id:"floor", required:false }, { id:"cabinet_width", label:"Szerokość szafki", plane_id:"cabinet" }, { id:"cabinet_height", label:"Wysokość szafki", plane_id:"cabinet" }, { id:"cabinet_door_width", label:"Szerokość prawych drzwiczek", plane_id:"cabinet", required:false }],
  references: [{ id:"wide", source_id:"xiaomi", plane_id:"floor", width:100, height:100, points }],
};
const room = { building_id:"home", level_id:"i", room_id:"salon" };
const frame_ref = { source_id:"xiaomi", device_id:"cam", session_id:"stream", epoch:"e", sequence:1, captured_ms:123, sha256:"a".repeat(64), width:100, height:100, modality:"rgb" };

const correctedHeading = [64,54];
function assertProjectedHeading(position, heading) {
  // Intersection of the fixture's AB and DC, calculated independently from their slopes.
  const vanishX = (90 + 30 * 28 / 66 - 24 - 10 * 12 / 48) / (30 / 66 - 10 / 48);
  const vanishY = 24 - 10 * (vanishX - 12) / 48;
  const dx = heading[0] - position[0], dy = heading[1] - position[1];
  const vx = vanishX - position[0], vy = vanishY - position[1];
  assert.ok(Math.abs(dx * vy - dy * vx) / (Math.hypot(dx, dy) * Math.hypot(vx, vy)) < 1e-8);
  assert.ok(dx * vx + dy * vy > 0);
  // A raw image-space vector parallel to AB is not the floor direction from P.
  assert.ok(Math.abs(dx * -10 - dy * 48) / (Math.hypot(dx, dy) * Math.hypot(48, 10)) > .01);
}
async function displayedDirection(photo) {
  const marker = photo.locator("[data-direction] line").first();
  await marker.waitFor();
  const values = await Promise.all(["x1", "y1", "x2", "y2"].map(attribute => marker.getAttribute(attribute)));
  return { position:values.slice(0,2).map(Number), heading:values.slice(2).map(Number) };
}
async function run() {
  const bundle = await build({
    stdin: { contents: `
      import { createRoot } from "react-dom/client";
      import { RoomCalibration } from "./web-next/room-calibration";
      import styles from "./web-next/vision.module.css";
      const request = async (path, init) => window.mock(path, { method:init?.method, body:init?.body });
      window.frames = {current:[{source_id:"xiaomi",origin:"upload",images:{rgb:${JSON.stringify(image)}},frame_ref:${JSON.stringify(frame_ref)}},{source_id:"rider",session_id:"rider-live",origin:"upload",images:{rgb:${JSON.stringify(image)}}}]};
      const dirty = value => { window.calibrationDirty = value; };
      createRoot(document.getElementById("app")).render(<div className={styles.panel}><RoomCalibration request={request} frames={window.frames} roomScope={{building:"home",level:"i",room:"salon"}} onDirty={dirty}/></div>);
      `, resolveDir:root, loader:"tsx" }, jsx:"automatic", nodePaths:[join(host,"node_modules")], bundle:true, write:false, outdir:"out", define:{ "process.env.NODE_ENV":'"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport:{ width:1150, height:900 } });
    const calls = [], errors = [];
    let session = { id:"s1", room_id:"salon", room, template_id:template.id, revision:1, state:"draft", measurements:{ AB:100, AD:50, E_x:-25 }, captures:[], results:[] };
    let profiles = [];
    const foreignRoom = { building_id:"home", level_id:"i", room_id:"bedroom" };
    const foreignProfile = { id:"foreign", room_id:"bedroom", room:foreignRoom, template_id:template.id, revision:1, results:[] };
    page.on("pageerror", error => errors.push(error.message));
    await page.exposeFunction("mock", (path, init) => {
      const body = init.body ? JSON.parse(init.body) : undefined;
      calls.push({ path, method:init.method, body });
      if (path.endsWith("/missions/calibration-measurements")) {
        assert.deepEqual(body, { profile_id:"p1", revision:1 });
        return { unit:"cm", measurements:session.measurements };
      }
      if (path.endsWith("/templates")) return { templates:[template], rooms:[{ room, label:"Dom / I / Salon" }, {room:foreignRoom, label:"Sypialnia"}] };
      if (path.endsWith("/profiles")) return { profiles:[...profiles, foreignProfile] };
      if (path.endsWith("/sessions") && !init.method) return { sessions:session ? [session] : [] };
      if (path.endsWith("/sessions")) {
        assert.deepEqual(body, { room_id:"salon", room, template_id:template.id, rectangle_mode:true });
        session = { id:profiles.length ? "s2" : "s1", room_id:"salon", room, template_id:template.id, revision:1, state:"draft", rectangle_mode:true, measurements:profiles.length ? { ...session.measurements } : {}, captures:profiles.length ? structuredClone(session.captures) : [], stations:[], results:[] };
        return session;
      }
      if (path.endsWith("/image")) return { image };
      if (session && path.endsWith("/sessions/" + session.id) && init.method === "DELETE") {
        const id = session.id;
        session = undefined;
        return { deleted:id };
      }
      if (session && path.endsWith("/sessions/" + session.id)) return session;
      if (path.endsWith("/measurements")) {
        assert.equal(body.rectangle_mode, true);
        session.rectangle_mode = true;
        for (const id of body.remove ?? []) delete session.measurements[id];
        Object.assign(session.measurements, body.values);
      }
      if (path.includes("/captures/") && init.method === "DELETE") {
        session.captures = session.captures.filter(item => !path.endsWith("/" + item.id));
      }
      if (path.endsWith("/captures")) {
        assert.equal(body.role, "fit");
        if (body.source_id === "xiaomi") {
          assert.deepEqual(body.frame_ref, frame_ref);
          assert.equal(body.native_resolution, true);
          assert.equal(body.xiaomi_view.orientation_confirmed, true);
        } else {
          assert.ok(["rider","loona"].includes(body.source_id));
          assert.equal(body.native_resolution, undefined);
          assert.equal(body.frame_ref, undefined);
          assert.equal(body.station_id, session.stations.find(item => item.source_id === body.source_id).id);
          assert.equal(body.plane_id, "cabinet");
        }
        session.captures.push({ id:`c${session.captures.length + 1}`, source_id:body.source_id, plane_id:body.plane_id, role:body.role, width:100, height:100, points:body.plane_id === "floor" ? {...corners, F:points.F, H:points.H} : cabinetCorners, confirmed:false, xiaomi_view:body.xiaomi_view, station_id:body.station_id, ...(body.native_resolution ? { capture_metadata:{geometry:"xiaomi_native_snapshot"} } : {}) });
      }
      if (path.endsWith("/stations")) {
        assert.ok(["rider","loona"].includes(body.source_id));
        assert.equal(body.scene_capture_id, "c1");
        const id = body.source_id === "rider" ? "r1" : "r2";
        if (body.id) assert.equal(body.id, id);
        if (!body.id) assertProjectedHeading(body.position, body.heading);
        const item = { ...body, id, status:body.cabinet_distance_cm === null ? "awaiting_distance" : "awaiting_cabinet_calibration" };
        // Represent a stored station whose operator adjusted the heading.
        if (!body.id && body.source_id === "rider") item.heading = correctedHeading;
        session.stations = [...session.stations.filter(previous => previous.id !== id), item];
      }
      if (path.endsWith("/correspondences")) {
        const capture = session.captures.find(item => item.id === body.capture_id);
        const fit = capture.plane_id === "floor" ? corners : cabinetCorners;
        for (const [id, point] of Object.entries(fit)) {
          assert.ok(body.points[id] && Math.hypot(body.points[id][0] - point[0], body.points[id][1] - point[1]) < 1);
        }
        assert.ok(Object.keys(body.points).every(id => id in fit || ["E","G"].includes(id)));
        Object.assign(capture, body, { confirmed:true });
      }
      if (path.endsWith("/solve") || path.endsWith("/validate")) {
        const hasTape = !!session.captures[0].tape;
        const hasNatural = !!(session.measurements.EG && session.captures[0].points.E && session.captures[0].points.G);
        const status = hasTape || hasNatural ? "validated" : "calibrated";
        session.state = path.endsWith("/validate") ? status : "solved";
        session.results = [{ source_id:"xiaomi", plane_id:"floor", capture_id:"c1", status, fit_count:4, reason:status === "validated" ? "local_plane_validated" : "local_plane_calibrated", validation_kind:hasNatural && hasTape ? "rectangle_natural_tape" : hasNatural ? "rectangle_natural" : hasTape ? "rectangle_tape" : "rectangle_dimensions", natural_check_status:hasNatural ? "passed" : session.measurements.EG ? "missing_points" : "not_configured", ...(hasTape ? { tape_error_cm:0.6 } : {}), ...(hasNatural ? { natural_error_cm:0.7 } : {}) }];
        for (const station of session.stations ?? []) {
          const linked = session.captures.find(item => item.station_id === station.id && item.confirmed);
          if (station.cabinet_distance_cm && linked && session.measurements.cabinet_width && session.measurements.cabinet_height) {
            station.status = "complete";
            station.position_cm = [28.2, 56.78];
            station.heading_deg = station.source_id === "rider" ? 358.67 : 0;
            session.results.push({source_id:station.source_id, plane_id:"cabinet", capture_id:linked.id, cabinet_region:linked.cabinet_region, status:"calibrated", fit_count:4, validation_kind:"rectangle_dimensions"});
          }
        }
      }
      if (path.endsWith("/commit")) {
        const revision = profiles.length + 1;
        session.profile_id = `p${revision}`; session.state = "committed";
        profiles.push({ id:session.profile_id, room_id:"salon", room, template_id:template.id, revision, results:session.results });
      }
      return session;
    });
    await page.setContent('<main id="app"></main>');
    for (const output of bundle.outputFiles) {
      if (output.path.endsWith(".js")) await page.addScriptTag({ content:output.text });
      if (output.path.endsWith(".css")) await page.addStyleTag({ content:output.text });
    }
    // Resume an old draft, preserving legacy fields until explicit deletion.
    await page.getByRole("button", { name:/Salon · Szkic/ }).click();
    await page.waitForFunction(() => window.calibrationDirty === false);
    await page.getByRole("button", { name:/Wymiary/, exact:false }).filter({ hasText:"Wymiary" }).first().click();
    await page.getByRole("textbox", { name:"Szerokość A–B cm" }).fill("125,5");
    await page.waitForFunction(() => window.calibrationDirty === true);
    await page.getByRole("button", { name:"Wyczyść Długość A–D" }).click();
    await page.getByRole("button", { name:"Zapisz wymiary" }).click();
    await page.waitForFunction(() => window.calibrationDirty === false);
    await page.getByRole("button", { name:"Usuń wszystkie wymiary" }).waitFor();
    assert.deepEqual(session.measurements, { AB:125.5, E_x:-25 });
    page.once("dialog", dialog => dialog.accept());
    await page.getByRole("button", { name:"Usuń wszystkie wymiary" }).click();
    assert.deepEqual(session.measurements, {});
    await page.getByRole("button", { name:"Lista sesji" }).click();
    page.once("dialog", dialog => dialog.accept());
    await page.getByRole("button", { name:"Usuń szkic" }).click();
    await page.getByText("Nie ma otwartych szkiców.").waitFor();
    assert.equal(session, undefined);
    await page.getByRole("button", { name:"Nowa sesja" }).click();
    await page.getByRole("checkbox", { name:/Potwierdzam, że kamera Xiaomi/ }).check();
    await page.waitForFunction(() => window.calibrationDirty === true);
    await page.evaluate(ref => window.frames.current.push({source_id:"xiaomi", origin:"upload", session_id:"other-stream", images:{rgb:window.frames.current[0].images.rgb}, frame_ref:{...ref, device_id:"other-cam", session_id:"other-stream"}}), frame_ref);
    const xiaomiChoice = page.getByRole("combobox", { name:"Urządzenie Xiaomi" });
    await xiaomiChoice.waitFor();
    assert.equal(await page.getByRole("button", { name:"Wykonaj ujęcie" }).isEnabled(), false);
    await xiaomiChoice.selectOption("cam");
    await page.getByRole("button", { name:"Wykonaj ujęcie" }).click();
    await page.waitForFunction(() => window.calibrationDirty === false);
    await page.evaluate(() => { window.frames.current = window.frames.current.filter(frame => frame.frame_ref?.device_id !== "other-cam"); });
    page.once("dialog", dialog => dialog.accept());
    await page.getByRole("button", { name:"Usuń ujęcie" }).click();
    await page.getByRole("heading", { name:"Ujęcia w sesji · 0" }).waitFor();
    await page.getByRole("button", { name:"Wykonaj ujęcie" }).click();
    await page.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    await page.getByRole("textbox", { name:"Szerokość A–B cm" }).fill("125,5");
    await page.getByRole("textbox", { name:"Długość A–D cm" }).fill("100");
    const measurementPhoto = page.getByRole("img", { name:"Nowe zdjęcie z odcinkiem do zmierzenia" });
    await measurementPhoto.waitFor();
    assert.equal(await measurementPhoto.locator("[data-point=A] circle").count(), 1);
    assert.equal(await measurementPhoto.locator("[data-point=F]").count(), 0);
    assert.equal(await measurementPhoto.locator('[data-measurement=AB][data-active="false"]').count(), 1);
    assert.equal(await measurementPhoto.locator('[data-measurement=AD][data-active="true"]').count(), 1);
    assert.equal(await measurementPhoto.locator("[data-point=P]").count(), 1);
    assert.equal(await measurementPhoto.locator("[data-point=K]").count(), 1);
    assert.equal(await measurementPhoto.locator("[data-direction]").count(), 1);
    const initialDirection = await displayedDirection(measurementPhoto);
    assertProjectedHeading(initialDirection.position, initialDirection.heading);
    assert.equal(await page.getByText("100 × 100 px · natywne ujęcie", { exact:true }).count(), 2);
    await page.getByRole("button", { name:"Zapisz wymiary" }).click();
    await page.getByRole("button", { name:"Oblicz i sprawdź kalibrację" }).click();
    await page.locator("article").getByText("Skalibrowane z wymiarów", { exact:true }).waitFor();
    assert.equal(await page.getByText("Błąd miarki", { exact:true }).count(), 0);
    await page.getByRole("button", { name:"Zapisz profil i dowody" }).click();
    await page.getByText("Profil zapisany.").waitFor();
    assert.equal(session.captures.length, 1);
    assert.equal(session.captures[0].tape, undefined);
    assert.deepEqual(session.measurements, { AB:125.5, AD:100 });
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("button", { name:"Pobierz pomiary do map" }).click(),
    ]);
    assert.equal(download.suggestedFilename(), "pomiary-salon.json");
    // Correct existing dimensions and points without taking a new image.
    await page.getByRole("button", { name:"Popraw pomiary lub ujęcia" }).click();
    assert.equal(await page.getByRole("textbox", { name:"Szerokość A–B cm" }).inputValue(), "125.5");
    assert.equal(await page.getByRole("textbox", { name:"Długość A–D cm" }).inputValue(), "100");
    await page.getByRole("textbox", { name:/Odcinek kontrolny E–G/ }).fill("80");
    await page.getByRole("button", { name:"Zapisz wymiary" }).click();
    await page.getByRole("button", { name:"Lista sesji" }).click();
    await page.getByRole("button", { name:"Popraw pomiary lub ujęcia" }).click();
    assert.equal(calls.filter(item => item.path.endsWith("/sessions") && item.method === "POST").length, 2);
    await page.getByRole("button", { name:/Xiaomi · Dywan/ }).click();
    const editor = page.getByRole("region", { name:"Potwierdzenie punktów na ujęciu" });
    const svg = editor.locator('svg[role="img"]').first();
    await svg.waitFor();
    assert.equal(await editor.locator("svg [data-point=P]").count(), 1);
    assert.equal(await editor.locator("svg [data-direction]").count(), 1);
    let bounds = await svg.boundingBox();
    // Keyboard placement changes a saved corner locally. Navigation and calculation stay blocked until discarded.
    await editor.getByRole("button", { name:/^A narożnik/ }).click();
    await svg.focus();
    await svg.press("ArrowRight");
    await svg.press("Enter");
    await editor.getByText("Niezapisane zmiany", { exact:true }).waitFor();
    assert.equal(await page.getByRole("button", { name:"Oblicz i sprawdź kalibrację" }).isEnabled(), false);
    assert.equal(await page.getByRole("button", { name:"Wynik i zapis" }).isEnabled(), false);
    assert.equal(await page.getByRole("button", { name:"Lista sesji" }).isEnabled(), false);
    await editor.getByRole("button", { name:"Odrzuć niezapisane zmiany" }).click();
    await editor.getByText("Zapisane", { exact:true }).waitFor();
    await svg.waitFor();
    bounds = await svg.boundingBox();
    await editor.getByRole("button", { name:/E kontrola/ }).click();
    await svg.click({ position:{ x:bounds.width * points.E[0] / 100, y:bounds.height * points.E[1] / 100 } });
    await editor.getByRole("button", { name:"Pomiń punkty kontroli" }).click();
    await editor.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    await page.getByRole("button", { name:"Oblicz i sprawdź kalibrację" }).click();
    await page.locator("article").getByText("Skalibrowane z wymiarów", { exact:true }).waitFor();
    await page.getByText("Odcinek kontrolny został zmierzony. Wskaż oba jego punkty na zdjęciu, aby go sprawdzić.").waitFor();
    await page.getByRole("button", { name:"Sprawdź lub popraw ujęcie" }).click();
    await svg.waitFor();
    bounds = await svg.boundingBox();
    await editor.getByRole("button", { name:/E kontrola/ }).click();
    await svg.click({ position:{ x:bounds.width * points.E[0] / 100, y:bounds.height * points.E[1] / 100 } });
    await editor.getByRole("button", { name:/G kontrola/ }).click();
    await svg.click({ position:{ x:bounds.width * points.G[0] / 100, y:bounds.height * points.G[1] / 100 } });
    await editor.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    await page.getByRole("button", { name:"Oblicz i sprawdź kalibrację" }).click();
    await page.locator("article").getByText("Sprawdzone odcinkiem", { exact:true }).waitFor();
    await page.getByText("0.70 cm", { exact:true }).waitFor();
    assert.equal(await page.getByText("Błąd miarki", { exact:true }).count(), 0);
    await page.getByRole("button", { name:"Sprawdź lub popraw ujęcie" }).click();
    await svg.waitFor();
    assert.equal(await editor.locator("svg [data-point=E]").count(), 1);
    assert.equal(await editor.locator("svg [data-point=G]").count(), 1);
    // Optional tape on the same image, with both independent checks reported.
    await editor.getByRole("button", { name:"Dodaj miarkę (opcjonalnie)" }).click();
    await editor.getByRole("button", { name:"M1 miarka" }).click();
    await svg.waitFor();
    bounds = await svg.boundingBox();
    await svg.click({ position:{ x:bounds.width * .2, y:bounds.height * .5 } });
    await svg.click({ position:{ x:bounds.width * .8, y:bounds.height * .5 } });
    await editor.getByLabel("Miarka · odległość pomiędzy kreskami M1 i M2").fill("50");
    await editor.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    await page.getByRole("button", { name:"Oblicz i sprawdź kalibrację" }).click();
    await page.getByText("0.60 cm", { exact:true }).waitFor();
    assert.equal(await page.getByText("Mediana kontroli").count(), 0);
    await page.locator("article").getByText("Sprawdzone odcinkiem i miarką", { exact:true }).waitFor();
    // Capture a separate robot frame directly below the rug photo.
    await page.getByRole("navigation", { name:"Etapy kalibracji" }).getByRole("button", { name:"Scena Xiaomi" }).click();
    const direct = page.getByRole("region", { name:"Zdjęcie robota w punkcie P" });
    await direct.waitFor();
    assert.equal(await direct.getByRole("button", { name:/Zrób zdjęcie referencyjne robota/ }).isEnabled(), false);
    await direct.getByRole("combobox", { name:"Wybierz robota" }).selectOption("loona");
    assert.equal(await direct.getByRole("button", { name:/Zrób zdjęcie referencyjne robota/ }).isEnabled(), false);
    await direct.getByRole("combobox", { name:"Wybierz robota" }).selectOption("rider");
    await direct.getByRole("button", { name:/Zrób zdjęcie referencyjne robota/ }).click();
    const station = page.getByRole("region", { name:"Ustawienie robota" });
    await station.waitFor();
    assert.equal(await station.getByRole("combobox", { name:"Robot" }).inputValue(), "rider");
    const stationPhoto = station.getByRole("img", { name:/Zdjęcie Xiaomi do wyznaczenia/ });
    await stationPhoto.waitFor();
    assert.equal(await stationPhoto.locator("[data-point=P]").count(), 1);
    assert.equal(await stationPhoto.locator("[data-point=K]").count(), 1);
    assert.equal(await stationPhoto.locator("[data-direction]").count(), 1);
    assert.equal(await stationPhoto.locator("[data-measurement=AB]").count(), 1);
    assert.equal(session.captures[0].source_id, "xiaomi");
    assert.equal(session.captures[1].source_id, "rider");
    assert.equal(session.captures[1].station_id, "r1");
    assert.equal(session.stations[0].cabinet_distance_cm, null);
    assert.deepEqual((await displayedDirection(stationPhoto)).heading, correctedHeading);
    await page.getByRole("button", { name:/Xiaomi · Dywan/ }).click();
    assert.deepEqual((await displayedDirection(svg)).heading, correctedHeading);
    await page.getByRole("button", { name:/Rider-Pi · Szafka/ }).click();
    await editor.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    await station.getByLabel("Odległość od P do frontu szafki (cm)").fill("152,5");
    await page.waitForFunction(() => window.calibrationDirty === true);
    await station.getByRole("button", { name:"Zapisz poprawki ustawienia" }).click();
    await page.waitForFunction(() => window.calibrationDirty === false);
    await station.getByRole("button", { name:"Zrób zdjęcie referencyjne" }).and(station.locator("button:enabled")).waitFor();
    await page.getByRole("textbox", { name:"Szerokość szuflad CA–CB cm" }).fill("120");
    await page.getByRole("textbox", { name:"Wysokość CA–CD cm" }).fill("70");
    await page.getByRole("button", { name:"Zapisz wymiary" }).click();
    // Position the second robot at the same marker and retain its independent image.
    await page.getByRole("button", { name:"Zdjęcie dywanu · kolejny robot" }).click();
    await direct.waitFor();
    await direct.getByRole("combobox").selectOption("rider");
    assert.deepEqual((await displayedDirection(measurementPhoto)).heading, correctedHeading);
    await page.evaluate(rgb => window.frames.current.push({source_id:"loona", session_id:"loona-live", origin:"upload", images:{rgb}}), image);
    await direct.getByRole("combobox").selectOption("loona");
    const secondDirection = await displayedDirection(measurementPhoto);
    assertProjectedHeading(secondDirection.position, secondDirection.heading);
    assert.ok(Math.hypot(secondDirection.position[0] - points.G[0], secondDirection.position[1] - points.G[1]) < 1);
    await direct.getByRole("button", { name:/Zrób zdjęcie referencyjne robota/ }).click();
    await station.waitFor();
    assert.equal(await station.getByRole("combobox", { name:"Robot" }).inputValue(), "loona");
    assert.equal(session.captures[2].source_id, "loona");
    assert.equal(session.captures[2].station_id, "r2");
    assert.deepEqual(session.stations[0].position, session.stations[1].position);
    assert.deepEqual(session.stations[0].heading, correctedHeading);
    assert.deepEqual(session.stations[1].heading, secondDirection.heading);
    await editor.getByRole("combobox", { name:"Widoczny front szafki" }).selectOption("right_door");
    bounds = await svg.boundingBox();
    for (const [x, y] of Object.values(cabinetCorners)) {
      await svg.click({ position:{ x:bounds.width * x / 100, y:bounds.height * y / 100 } });
    }
    await editor.getByRole("button", { name:"Potwierdź i zapisz punkty" }).click();
    assert.equal(session.captures[2].cabinet_region, "right_door");
    await station.getByLabel("Odległość od P do frontu szafki (cm)").fill("152");
    await station.getByRole("button", { name:"Zapisz poprawki ustawienia" }).click();
    await page.getByRole("textbox", { name:/Szerokość prawych drzwiczek CA–CB/ }).fill("42,5");
    await page.getByRole("button", { name:"Wynik i zapis" }).click();
    await page.getByText(/Ustawienie kompletne/).first().waitFor();
    await page.getByRole("button", { name:"Zapisz profil i dowody" }).click();
    await page.getByText("Profil zapisany.").waitFor();
    await page.getByRole("button", { name:"Lista sesji" }).click();
    assert.equal(await page.getByRole("button", { name:"Zobacz wyniki" }).count(), 1);
    assert.equal(await page.getByText("bedroom", {exact:true}).count(), 0);
    assert.equal(await page.getByText("Sypialnia", {exact:true}).count(), 0);
    assert.equal(await page.getByText(/rev\.|Rewizja/).count(), 0);
    await page.getByRole("button", { name:"Zobacz wyniki" }).click();
    await page.getByText("Profil zapisany.").waitFor();
    assert.deepEqual(session.measurements, { AB:125.5, AD:100, EG:80, cabinet_width:120, cabinet_height:70, cabinet_door_width:42.5 });
    await page.getByText("42,5 cm", { exact:true }).waitFor();
    assert.equal(session.captures[0].tape.length_cm, 50);
    assert.equal(session.stations[0].cabinet_distance_cm, 152.5);
    assert.equal(calls.filter(item => item.path.endsWith("/captures")).length, 4);
    assert.equal(calls.filter(item => item.path.includes("/templates/") && item.path.includes("/references/")).length, 0);
    assert.equal(await page.getByRole("button", { name:"Usuń szkic" }).count(), 0);
    await page.getByRole("button", {name:"Zobacz ustawienia robotów"}).click();
    await station.getByText("Stanowisko referencyjne",{exact:true}).waitFor();
    await station.getByText("Położenie P w układzie dywanu (X, Y) · 28,2 cm / 56,78 cm",{exact:true}).waitFor();
    await station.getByText("Kierunek P → K względem osi A→B · 358,67°",{exact:true}).waitFor();
    await page.getByRole("button",{name:"Loona · pozycja 2", exact:true}).click();
    await station.getByText("Kierunek P → K względem osi A→B · 0°",{exact:true}).waitFor();
    await page.getByRole("button", {name:"Wynik i zapis"}).click();
    await page.locator("article").filter({hasText:"Xiaomi · Dywan"}).getByRole("button", {name:"Zobacz ujęcie"}).click();
    const recordedStation = editor.getByRole("combobox", {name:"Zapisane ustawienie robota"});
    await recordedStation.selectOption("r1");
    assert.deepEqual((await displayedDirection(svg)).heading, correctedHeading);
    await editor.getByText("Kierunek P → K względem osi A→B · 358,67°",{exact:true}).waitFor();
    await recordedStation.selectOption("r2");
    assert.deepEqual((await displayedDirection(svg)).heading, secondDirection.heading);
    assert.deepEqual((await displayedDirection(measurementPhoto)).heading, secondDirection.heading);
    assert.deepEqual(errors, []);
    await page.setViewportSize({ width:390, height:844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    console.log("Room calibration wizard: reference, cm inputs, controls, capture, validation and commit OK");
  } finally { await browser.close(); }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
