/* Two-stage scan, immutable attempt navigation and directional evidence. */
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

const coverage = {
  schema_version:1, quality:"approximate_unsynchronized", reference:"first_saved_pose_heading",
  has_reference:true, start_yaw_deg:10, yaw_bins:12, total_bins:36, position_cells:1, position_cell_m:.5,
  observations_with_pose:3, observation_batches:4, trajectory_samples:12,
  geometry:{status:"scene_partial", scope:"single_room", wall_layers:6, floor_layers:1, ceiling_layers:0, mesh_layers:1},
  stage1_status:"scene_partial", stage2_status:"completed_partial", completion:"completed_partial",
  bands:["down","level","up"].map(pitch_band => ({ pitch_band, sectors:Array.from({length:12}, (_,yaw_index) => {
    const paired = pitch_band === "level" && yaw_index === 0;
    const rgb = pitch_band === "level" && yaw_index === 1;
    const depth = pitch_band === "down" && yaw_index === 2;
    return {yaw_index,rgb_count:paired || rgb ? 1:0,depth_count:paired || depth ? 1:0,paired_count:paired?1:0};
  }) })),
};
const attempts = [
  {session_id:"operation", status:"finished", created_ms:1, updated_ms:2, transfer_status:"committed", coverage:null},
  {session_id:"attempt-two", parent_session_id:"operation", status:"finished", created_ms:3, updated_ms:4, transfer_status:"committed", coverage,
    started_at:"2026-01-01T10:10:00Z",finished_at:"2026-01-01T10:10:12.500Z"},
  {session_id:"attempt-three", parent_session_id:"operation", status:"finished", created_ms:5, updated_ms:6, transfer_status:"committed",
    started_at:"2026-01-01T10:05:00Z",finished_at:"2026-01-01T10:05:15Z",
    coverage:{...coverage, has_reference:false, observations_with_pose:0, stage2_status:"interrupted", completion:"tracking_interrupted",
      bands:coverage.bands.map(band => ({...band,sectors:band.sectors.map(sector => ({...sector,rgb_count:0,depth_count:0,paired_count:0}))}))}},
];
attempts.forEach((attempt, i) => { attempt.capture_id = "capture-" + String(i).repeat(32); attempt.manifest_sha256 = String(i).repeat(64); });
const groupCapture = index => ({session_id:attempts[index].session_id,capture_id:attempts[index].capture_id,manifest_sha256:attempts[index].manifest_sha256,root_capture_id:attempts[index].capture_id});
const rawLegacyCoverage = {...coverage, paired_bins:21, target_complete:false, samples:62, position_span_m:.2,
  bands:coverage.bands.map(band => ({...band, sectors:band.sectors.map(sector => {
    const rawPair = band.pitch_band === "level" || (band.pitch_band === "down" && sector.yaw_index < 9);
    return {...sector, rgb_count:Number(rawPair), depth_count:Number(rawPair), paired_count:Number(rawPair)};
  })}))};
const aggregate = {schema_version:1,operation_id:"operation",quality:"approximate_unsynchronized",groups:[
  {group_id:"a".repeat(64),alignment:"local_only", anchor_capture_id:attempts[0].capture_id,captures:[groupCapture(0)],coverage:rawLegacyCoverage,geometry_qualification:"unverified",resume_status:"relocalize_required"},
  {group_id:"b".repeat(64),alignment:"scene_relocalized",anchor_capture_id:attempts[2].capture_id,captures:[groupCapture(2),groupCapture(1)],coverage:{...coverage,paired_bins:1,target_complete:false,samples:3,position_span_m:0},geometry_qualification:"unverified",resume_status:"relocalize_required"},
]};
const artifact = modality => ({ artifact_id:modality, modality, media_type:"application/json", size_bytes:100, received_bytes:100, verified:true });
const sessions = attempts.map((attempt, i) => ({
  schema_version:1, session_id:attempt.session_id, parent_session_id:attempt.parent_session_id,
  label:"Salon Quest", status:"finished", created_ms:attempt.created_ms, updated_ms:attempt.updated_ms,
  building_id:"home",level_id:"floor",room_id:"salon",scan_profile:"quest_comprehensive",attempts,
  sources:[{ source:"quest", status:"published", error:null, map:null, input_map:null, layer_count:8,
    sample_count:null, point_count:null, input_kind:"map", capture_available:false,
    bundle:{ capture_id:attempt.capture_id, attempt_id:"attempt-"+i, status:"committed", manifest_sha256:attempt.manifest_sha256,
      artifacts:(i === 0 ? ["scene","rgb"] : ["scene","rgb","depth","trajectory","calibration","observations"]).map(artifact), map:null }
  }],
}));

async function run() {
  const bundle = await build({
    stdin:{ contents:`
      import { createRoot } from "react-dom/client";
      import { SpatialScans } from "./web-next/spatial-scans";
      import { translate } from "./web-next/messages";
      import { parseCoverage } from "./web-next/spatial-scan-coverage";
      window.parseCoverage = parseCoverage;
      const request = (path, init) => window.mock(path, { method:init?.method });
      const params = new URLSearchParams(location.search);
      createRoot(document.getElementById("app")).render(<SpatialScans request={request} uuid={()=>"new"} t={translate("pl")} onOpenMap={()=>{}} workspaceRoom={{building:"home",level:"floor",room:"salon"}} mode={params.has("active") ? "active" : "legacy"} initialSession={params.get("session") ?? undefined} onOpenHistory={id=>window.historySelected=id ?? null} onOpenMeasurements={id=>window.measurementsSelected=id ?? null}/>);
    `, resolveDir:root, loader:"tsx" }, jsx:"automatic", nodePaths:[join(host,"node_modules")],
    bundle:true, write:false, outdir:"out", define:{ "process.env.NODE_ENV":'"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport:{width:390,height:844} });
    const calls = [], errors = [];
    let activeRoot = false;
    let activeChild = false;
    page.on("pageerror", error => errors.push(error.message));
    await page.exposeFunction("mock", (path, init) => {
      calls.push({path,method:init.method});
      const groupPath = "/api/vision/v1/reconstruction/operations/operation/groups/" + "b".repeat(64);
      const localGroupPath = "/api/vision/v1/reconstruction/operations/operation/groups/" + "a".repeat(64);
      if (path === localGroupPath) return {operation_id:"operation", group_id:"a".repeat(64), status:"unavailable",result_id:"legacy",counts:{points:0,triangles:0,colored_vertices:0},captures:{accepted:0,rejected:1},qualification:{geometry:"unavailable",color:"unavailable",reasons:[]},rejected_captures:[{capture_id:attempts[0].capture_id,reason:"native_tracked_surface_unavailable"}]};
      if (path === groupPath) return {operation_id:"operation", group_id:"b".repeat(64), status:"not_built"};
      if (path === groupPath + "/build") return {operation_id:"operation",group_id:"b".repeat(64),status:"pending",result_id:"result-1",counts:{points:20,triangles:10,colored_vertices:0},captures:{accepted:2,rejected:0},qualification:{geometry:"pending",color:"unavailable",reasons:["color_registration_unavailable"]}};
      assert.equal(init.method,"GET");
      const values = sessions.map(session => ({...session, ...(activeRoot && session.session_id === "operation" ? {status:"open"} : {}),
        sources:session.sources.map(source => activeChild && session.session_id === "attempt-two" ? {...source,bundle:{...source.bundle,status:"uploading"}} : source),
        attempts:session.attempts.map(attempt => activeRoot && attempt.session_id === "operation" ? {...attempt,status:"open"} :
          activeChild && attempt.session_id === "attempt-two" ? {...attempt,transfer_status:"uploading"} : attempt)}));
      if (path === "/api/vision/v1/scans") return {sessions:[...values].reverse()};
      if (path === "/api/vision/v1/scans/operation/coverage") return aggregate;
      const session = values.find(item => path === "/api/vision/v1/scans/" + item.session_id);
      if (session) return session;
      if (path.startsWith("/api/vision/v1/reconstruction/captures/")) return {capture_id:path.split("/").at(-1),status:"not_built"};
      throw new Error("Unexpected request " + path);
    });
    await page.route("http://fixture/**", route => route.fulfill({ contentType:"text/html", body:'<div id="app"></div>' }));
    async function open(query = "") {
      await page.goto("http://fixture/" + query);
      await page.addScriptTag({ content:bundle.outputFiles.find(file => file.path.endsWith(".js")).text });
      await page.addStyleTag({ content:bundle.outputFiles.find(file => file.path.endsWith(".css")).text });
    }
    await open();
    await page.locator("[data-scan-attempts='3']").waitFor();
    await page.locator("[data-scan-attempt=attempt-two][aria-pressed=true]").waitFor();
    const operationCoverage = page.locator("[data-operation-coverage=ready]");
    const attemptCoverage = page.locator("[data-scan-bundle]");
    await operationCoverage.waitFor();
    await operationCoverage.getByText("Dopasowanie sceny potwierdzone", {exact:false}).first().waitFor();
    assert.equal(await operationCoverage.locator("td[data-direction-state=paired]").count(),1);
    const groupReconstruction = operationCoverage.locator("[data-group-reconstruction]");
    await groupReconstruction.getByRole("button", {name:"Przelicz model"}).click();
    await groupReconstruction.locator("xpath=self::*[@data-group-reconstruction='pending']").waitFor();
    await groupReconstruction.getByText("Punkty", {exact:false}).first().waitFor();
    await groupReconstruction.locator("[data-optical-geometry=pending]").getByText("Wygenerowano, wymaga kwalifikacji").waitFor();
    await groupReconstruction.locator("[data-optical-color=unavailable]").getByText("Nie uzyskano koloru powierzchni").waitFor();
    await groupReconstruction.getByText("Nie udało się odwzorować RGB na powierzchni.", {exact:false}).waitFor();
    assert.equal(await page.getByLabel("Wybierz skan").locator("option").count(),1);
    assert.equal(await page.getByLabel("Wybierz skan").inputValue(),"operation");
    assert.deepEqual(await page.locator("[data-scan-attempt]").evaluateAll(items => items.map(item => item.dataset.scanAttempt)),["operation","attempt-three","attempt-two"]);
    await page.locator("[data-scan-attempt=attempt-two]").getByText("Czas skanu 12.5 s").waitFor();
    await page.locator("[data-scan-attempt=operation]").click();
    await page.locator("[data-scan-geometry-status=unknown]").waitFor();
    await operationCoverage.getByRole("heading", {name:/Surowe pokrycie kierunków · 21\/36/}).waitFor();
    assert.equal(await operationCoverage.locator("td[data-direction-state=paired]").count(),21);
    await operationCoverage.getByText("Nawet przy 36/36 sektorach", {exact:false}).waitFor();
    await groupReconstruction.locator("[data-optical-geometry=unavailable]").getByText("Nie uzyskano powierzchni z tych danych").waitFor();
    await groupReconstruction.locator("[data-optical-color=unavailable]").getByText("Nie uzyskano koloru powierzchni").waitFor();
    await groupReconstruction.getByText("Brak powierzchni głębi powiązanej z układem śledzenia.", {exact:false}).waitFor();
    assert.ok(await page.locator("[data-scan-attempt=operation]").isDisabled());
    await page.locator("[data-scan-modality=depth]").getByText("Brak w archiwum").waitFor();
    assert.equal(await attemptCoverage.locator("[data-direction-state]").count(),0,"No invented directions for older archive");
    await page.getByText("Scena odebrana, zakres nieznany").waitFor();
    await page.locator("[data-scan-attempt=attempt-two]").click();
    await page.locator("[data-scan-geometry-status=scene_partial]").waitFor();
    assert.equal(await page.getByLabel("Wybierz skan").inputValue(),"operation");
    assert.equal(await attemptCoverage.locator("td[data-direction-state=paired]").count(),1);
    assert.equal(await attemptCoverage.locator("td[data-direction-state=missing]").count(),33);
    assert.equal(await attemptCoverage.locator("td[data-direction-state=rgb]").count(),1);
    assert.equal(await attemptCoverage.locator("td[data-direction-state=depth]").count(),1);
    await page.getByText("Brak warstw: Sufit").waitFor();
    await attemptCoverage.getByText("Uzupełnij kierunki o brakujące pary RGB i głębi").waitFor();
    await attemptCoverage.getByText("W górę · 0°, 30°, 60°", {exact:false}).waitFor();
    await page.getByText("Próbki trajektorii 12").waitFor();
    await page.locator("[data-scan-attempt=attempt-three]").click();
    await page.locator("[data-scan-sensor-status=interrupted]").waitFor();
    await page.getByText("Próbę przerwała utrata lub zmiana śledzenia.").waitFor();
    assert.equal(await attemptCoverage.locator("td[data-direction-state]").count(),0,"No reference direction when tracking is absent");
    await page.locator("[data-scan-attempt=operation]").click();
    await page.locator("[data-scan-geometry-status=unknown]").waitFor();
    await page.getByRole("button", {name:"Odśwież skany"}).click();
    await page.locator("[data-scan-geometry-status=unknown]").waitFor();
    assert.ok(await page.locator("[data-scan-attempt=operation]").isDisabled(), "Refresh preserves historical selection");
    assert.deepEqual(errors,[]);
    assert.ok(calls.every(call => !call.path.endsWith("/attempts")),"Summary reused from existing session response");
    assert.ok(calls.filter(call => call.path === "/api/vision/v1/scans").length <= 2);
    assert.equal(calls.filter(call => call.path === "/api/vision/v1/scans/operation/coverage").length,1,"Attempt selection and scan refresh reuse exact coverage");
    const malformed = structuredClone(coverage);
    malformed.bands[0].sectors[0].yaw_index = 1;
    assert.equal(await page.evaluate(data => !!window.parseCoverage(data), malformed),false);
    const beforeEmpty = calls.length;
    await open("?active");
    await page.getByText("Brak aktywnych skanów w tym pomieszczeniu.").waitFor();
    assert.equal(await page.getByLabel("Wybierz skan").count(),0);
    await page.getByRole("button",{name:"Rekonstrukcje i wersje"}).click();
    assert.equal(await page.evaluate(()=>window.historySelected),null);
    assert.deepEqual(calls.slice(beforeEmpty).map(call => call.path),["/api/vision/v1/scans"]);

    const beforeArchived = calls.length;
    await open("?active&session=attempt-two");
    await page.locator("[data-scan-session=finished]").waitFor();
    await page.locator("[data-scan-attempt=attempt-two][aria-pressed=true]").waitFor();
    await page.locator("[data-operation-coverage=ready][data-coverage-view=progress]").waitFor();
    await page.getByRole("button",{name:"Dane pomiarowe",exact:true}).click();
    assert.equal(await page.evaluate(()=>window.measurementsSelected),"attempt-two");
    assert.equal(await page.locator("[data-scan-reconstruction]").count(),0);
    assert(!calls.slice(beforeArchived).some(call=>call.path.startsWith("/api/vision/v1/reconstruction/captures/")));

    activeRoot = true;
    await open("?active");
    await page.locator("[data-scan-session=open]").waitFor();
    await page.locator("[data-scan-attempt=operation][aria-pressed=true]").waitFor();
    assert.equal(await page.getByLabel("Wybierz skan").locator("option").count(),1);
    await page.locator("[data-scan-attempt=attempt-two]").click();
    await page.locator("[data-scan-session=finished]").waitFor();
    await page.getByRole("button",{name:"Wróć do operacji skanowania"}).click();
    await page.locator("[data-scan-session=open]").waitFor();
    await page.getByRole("button",{name:"Rekonstrukcja offline · Dane źródłowe skanu"}).click();
    await page.locator("[data-scan-reconstruction=not_built]").waitFor();
    const beforeExternalFinish = calls.length;
    activeRoot = false;
    await page.locator("[data-scan-session=finished]").waitFor({timeout:20000});
    assert.equal(await page.getByLabel("Wybierz skan").locator("option").count(),1,
      "The open operation remains selected after another client completes it");
    assert(!calls.slice(beforeExternalFinish).some(call=>call.path === "/api/vision/v1/scans"),
      "Operation status changes are discovered from the existing detail poll");
    activeChild = true;
    const beforeChildUpload = calls.length;
    await open("?active");
    await page.locator("[data-scan-session=finished]").waitFor();
    assert.equal(await page.getByLabel("Wybierz skan").inputValue(),"operation");
    const rootPolls = () => calls.slice(beforeChildUpload).filter(call => call.path === "/api/vision/v1/scans/operation").length;
    await page.locator("[data-scan-attempt=attempt-two]").getByText("Transfer w toku").waitFor();
    activeChild = false;
    const delay = 100;
    for (let i=0; i<100 && rootPolls()<2; i++) await new Promise(resolve => setTimeout(resolve,delay));
    assert.ok(rootPolls()>=2,"Finished root must continue polling while a child uploads");
    await page.locator("[data-scan-attempt=attempt-two]").getByText("Transfer zakończony").waitFor();
    const finishedPolls = rootPolls();
    await new Promise(resolve => setTimeout(resolve,3500));
    assert.equal(rootPolls(),finishedPolls,"Polling stops when all attempts and uploads complete");
    assert.deepEqual(errors,[]);
    console.log("Scan coverage, active operation separation and attempt navigation verified");
  } finally { await browser.close(); }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
