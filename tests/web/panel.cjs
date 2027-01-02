/* Run from the module with a local Venom web-next installation. All browser
 * requests are intercepted. An optional loopback-only origin must be an
 * isolated Vision API fixture. No device or network stream is needed. */
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(
  process.env.VENOM_WEB || join(__dirname, "../../../../web-next"),
);
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const ts = fromHost("typescript");
const root = resolve(__dirname, "../..");
const origin = process.env.VISION_TEST_ORIGIN;
if (origin && !/^http:\/\/127\.0\.0\.1:\d+$/.test(origin))
  throw Error("Isolated loopback fixture required");

function typecheck() {
  const cfg = ts.parseJsonConfigFileContent(
    {
      compilerOptions: {
        strict: true,
        noEmit: true,
        skipLibCheck: true,
        moduleResolution: "bundler",
        jsx: "react-jsx",
        target: "es2022",
        module: "esnext",
        typeRoots: [host + "/node_modules/@types"],
        paths: {
          "@/*": [host + "/*"],
          react: [host + "/node_modules/@types/react/index.d.ts"],
          "react/*": [host + "/node_modules/@types/react/*"],
          "lucide-react": [host + "/node_modules/lucide-react"],
        },
      },
      files: [
        "web-next/page.tsx",
        host + "/node_modules/next/types/global.d.ts",
      ],
    },
    ts.sys,
    root,
  );
  const program = ts.createProgram(cfg.fileNames, cfg.options);
  const errors = [...cfg.errors, ...ts.getPreEmitDiagnostics(program)];
  if (errors.length)
    throw Error(
      ts.formatDiagnostics(errors, {
        getNewLine: () => "\n",
        getCurrentDirectory: () => root,
        getCanonicalFileName: (f) => f,
      }),
    );
  console.log("TypeScript OK");
}

const status = {
  live_profiles: { default: "provider" },
  stereo: { requested: "cpu", library_configured: true, cuda_disparities: "auto", cuda_paths: 4 },
  module_id: "vision",
  mode: "offline",
  sources: [
    "xiaomi",
    "usb",
    "rgbd",
    "rider",
    "loona",
    "quest",
    "rtsp",
    "recording",
  ].map((id) => ({
    id,
    name: id === "rgbd" ? "USB RGB-D" : id,
    motion: "fixed",
    streams: ["rgb"],
    capabilities: ["test"],
  })),
  models: [
    { id: "demo", name: "Demo", available: true, features: [] },
    { id: "hog", name: "HOG", available: true, features: ["objects"] },
  ],
};
function mock(body, img) {
  return {
    ...body,
    origin: body.rgb ? "upload" : "demo",
    width: 320,
    height: 180,
    images: {
      rgb: img,
      segmentation: img,
      ...(body.source_id === "rgbd" ? { depth: img, ir: img } : {}),
      ...(body.source_id === "quest" ? { right: img, depth: img } : {}),
    },
    objects: [
      {
        label: "vehicle",
        score: 0.91,
        bbox: [32, 45, 144, 90],
        track_id: 4,
        motion: "moving",
        distance_m: 2.31,
      },
    ],
    camera: { state: "stable", dx_px: 0, dy_px: 0 },
    diagnostics: { elapsed_ms: 2, inference_ms: 1, skew_ms: 0, device: "cpu", ...(body.source_id === "quest" ? { center_distance_m: 3.11, stereo_backend: "cuda", stereo_valid_fraction: 0.48 } : {}) },
    depth_kind: body.source_id === "quest" ? "stereo" : "sensor",
  };
}

async function run() {
  typecheck();
  const bundle = await build({
    stdin: {
      contents: `
      import { createRoot } from "react-dom/client";
      import VisionPanel from "./web-next/panel";
      async function request(url, init){
        const result = await fetch(url,init);
        if (!result.ok) throw Object.assign(Error(String(result.status)), { status: result.status });
        return result.json();
      }
      function camera({source,deviceId,transportEpoch,getFrame,onResult}) {
        window.cameraIdentity ??= {};
        window.cameraIdentity[source]={deviceId,transportEpoch};
        window.cameraImage=getFrame();
        window.cameraResults ??= {};
        window.cameraResults[source]=onResult;
        return ()=>{window.cameraStopped=true;delete window.cameraResults[source];};
      }
      const root = createRoot(document.getElementById("app"));
      const uuid = ()=>crypto.randomUUID();
      root.render(<VisionPanel request={request} startCamera={camera} uuid={uuid} language="pl"/>);
      window.changeTransport = () => root.render(<VisionPanel request={(url,init)=>request(url,init)} startCamera={camera} uuid={uuid} language="pl"/>);
    `,
      resolveDir: root,
      loader: "tsx",
    },
    jsx: "automatic",
    nodePaths: [join(host, "node_modules")],
    bundle: true,
    write: false,
    outdir: "out",
    define: { "process.env.NODE_ENV": '"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 960 },
    });
    page.setDefaultTimeout(9000);
    if (!origin) await page.addInitScript(() => {
      const subscribers = new Map();
      window.emitProviderState = (path, state) => {
        for (const subscriber of subscribers.get(path) || []) subscriber.onmessage?.({ data: JSON.stringify(state) });
      };
      window.failProviderSockets = (path) => {
        for (const [url, sockets] of subscribers) if (!path || path === url) for (const socket of sockets) socket.onerror?.();
      };
      window.WebSocket = class {
        constructor(url) {
          this.url = new URL(url).pathname;
          subscribers.set(this.url, [...(subscribers.get(this.url) || []), this]);
          queueMicrotask(() => this.onopen?.());
        }
        close() { subscribers.set(this.url, (subscribers.get(this.url) || []).filter(subscriber => subscriber !== this)); }
      };
    });
    const errors = [],
      requests = [];
    page.on("pageerror", (error) => errors.push(error.message));
    let catalogChecks = 0;
    page.on("request", request => { if (new URL(request.url()).pathname === "/api/vision/v1/status") catalogChecks++; });
    const base = origin || "http://127.0.0.1:12345";
    let img;
    let img43;
    let fail = false;
    const usbSession = "c".repeat(32);
    const usbStarts = [];
    let usbStatus = { state: "idle", session_id: null };
    let usbConnected = false;
    let usbEnabled = false;
    let usbStreaming = false;
    const usbPower = [];
    const usbPreviewReads = [];
    const usbInventoryReads = [];
    let wifiInventoryChecks = 0;
    let usbReason;
    const usbState = () => ({ connected: usbConnected, available: usbConnected, enabled: usbConnected ? usbEnabled : null,
      streaming: usbConnected && usbStreaming, reason: usbReason ?? (!usbConnected ? "unavailable" : !usbEnabled ? "powered_off" : usbStreaming ? "live" : "starting") });
    let usbDiscoveryGate = null;
    let staleUsbRead = null;
    let staleWifiRead = null;
    let failWifiPower = false;
    function holdRead() {
      let entered, finish;
      const started = new Promise(resolve => { entered = resolve; });
      const release = new Promise(resolve => { finish = resolve; });
      return { started, entered, release, finish };
    }
    let passivePreviews = false;
    let passivePreviewGate = null;
    let questProviderState = null;
    let questProviderError = 404;
    let questDepth = "stereo";
    let questEnvironment = false;
    let environmentMode = "pending";
    let frozenMode;
    const referenceId = "environment-reference";
    const geometryDigest = "e".repeat(64);
    const projectionRequest = {
      reference_id: referenceId, geometry_sha256: geometryDigest, evidence_sha256: "f".repeat(64),
      evidence: { status: "validated", origin: "measured", depth_kind: "sensor", camera_model: "undistorted_pinhole_axial_z",
        convention: "optical_to_local_xyzw", depth_sha256: "a".repeat(64), source_id: "quest", session_id: "env-session",
        map_id: "room", map_revision: "r2", map_sha256: "b".repeat(64), calibration_id: "external-cal",
        calibration_sha256: "c".repeat(64), width_px: 320, height_px: 180, valid_from_ms: 100, valid_until_ms: 300,
        pose: { frame:"quest-local", position_m:[0,0,0], orientation:[0,0,0,1] }, pose_ms:200, translation_error_m:0.01,
        rotation_error_rad:0.01, ray_error_per_m:0.01, depth_error_m:0.04, min_depth_m:0.25, max_depth_m:5, max_roi_depth_span_m:0.1 },
      mask_evidence: { status:"validated", sample:{source_id:"quest", session_id:"env-session", sequence:7, captured_ms:200, rgb_sha256:"d".repeat(64)},
        mask_sha256:"9".repeat(64) },
      mask_base64: "AQ==",
    };
    let duplicatePairedPreviews = false;
    let opticalStatus = { session_id: null, fit_poses: 0, rgb_coverage: [], ir_coverage: [], coverage_ready: false, rms_px: null, checks: [], quality: {} };
    let disconnectQuest = false;
    let freezeDepth = false;
    let sharedPreviewActive = false;
    let wifiConfigured = true;
    let wifiManaged = false;
    let wifiEnabled = false;
    const wifiState = () => wifiConfigured ? [{ entity_id: "switch.camera", active: sharedPreviewActive, ...(wifiManaged ? {available: true, enabled: wifiEnabled, streaming: sharedPreviewActive} : {}) }] : [];
    let robotsActive = false;
    let robotsAvailable = false;
    let robotControlsAvailable = false;
    let failRiderSnapshot = false;
    const loonaId = "12345678-1234-1234-1234-123456789abc";
    const scans = [];
    const previewRequests = [];
    let seq = 0;
    let mapMode = "empty";
    let failMapDetail = false;
    let invalidMapDetail = false;
    const mapRequests = [];
    const scanRequests = [];
    const scanSessions = new Map();
    let failQuestUpload = true;
    let failVacuumImport = true;
    let interruptFinish = true;
    const mapRef = record => ({ map_id: record.document.map_id, revision: record.document.revision, sha256: record.sha256 });
    const nativeFrame = { id: "native-grid", unit: "cell", handedness: "unknown", axes: ["image_right", "image_down", "normal"] };
    const metricFrame = { id: "quest-local", unit: "m", handedness: "right", axes: ["right", "up", "back"] };
    const localGrid = { kind: "grid", layer_id: "vacuum-grid", source_id: "h40", source_revision: "s1",
      frame_id: nativeFrame.id, status: "pending", width: 2, height: 2, origin: null, step: null, cells: [-1, 0, 1, -1], raw_cells_base64: "AAH/AA==", legend: {"255": "vendor-code"}, metadata: {adapter: "xiaomi.h40", rooms: [{id:"z1",name:"Strefa dzienna"}]} };
    const baseLayer = { source_id: "quest", source_revision: "s2", frame_id: metricFrame.id, status: "validated" };
    const mapRecords = [
      { sha256: "a".repeat(64), document: { schema_version: 1, map_id: "vacuum", revision: "r1",
        status: "pending", frame: nativeFrame, sources: [{ source_id: "h40", revision: "s1" }], layers: [localGrid] } },
      { sha256: "b".repeat(64), document: { schema_version: 1, map_id: "room", revision: "r2",
        status: "validated", frame: metricFrame, sources: [{ source_id: "quest", revision: "s2", metadata: { producer: "quest-webxr-dev-cdp" } }], layers: [
          { ...baseLayer, kind: "polygon", layer_id: "surface", semantic: "floor", vertices: [[-1, 0, -2], [1, 0, -2], [1, 0, 2], [-1, 0, 2]] },
          { ...baseLayer, kind: "mesh", layer_id: "mesh", vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles: [[0, 1, 2]] },
          { ...baseLayer, kind: "pointcloud", layer_id: "cloud", vertices: [[0, 0, 0], [1, 1, 1]] },
          { ...baseLayer, kind: "points", layer_id: "samples", vertices: [[0, 0, 0]] },
          { ...baseLayer, kind: "grid", layer_id: "registered-grid", width: 2, height: 2, origin: [-1, -2], step: 0.1, cells: [0, 1, -1, 0] },
          { ...baseLayer, kind: "grid", layer_id: "precision-grid", width: 2, height: 2, origin: [1e9, 1e9], step: 1e-12, cells: [0, 1, -1, 0] },
        ] } },
      { sha256: "c".repeat(64), document: { schema_version: 1, map_id: "usb-room", revision: "r3",
        building:"building-1", level:"level-1", room:"salon",
        status: "validated", frame: metricFrame, sources: [{ source_id: "vision-rgbd-reconstruction", revision: "s3" }], layers: [
          { ...baseLayer, source_id: "vision-rgbd-reconstruction", source_revision: "s3", kind: "points", layer_id: "usb-points", vertices: [[0, 0, 0]] },
        ] } },
    ];
    const mapSummaries = mapRecords.map(({ sha256, document: { layers, schema_version, sources, ...doc } }, index) =>
      ({ ...doc, created_ms: (index + 1) * 1000, sha256, sources, layer_count: layers.length,
        layer_summaries: layers.map(({layer_id, kind, semantic, source_id, source_revision, status}) => ({layer_id, kind, semantic, source_id, source_revision, status})) }));
    let locations = {buildings: [
      {id: "home", name: "Dom", levels: [{id: "ground", name: "Parter", rooms: []}]},
      {id: "building-1", name: "Budynek 1", levels: [{id: "level-1", name: "Poziom 1", rooms: [{id: "salon", name: "Salon"}]}]},
    ]};
    let roomBindings = {revision: 0, bindings: []};
    let bindingConflict = false;
    let sharedRoom = false;
    let roomContextGate = null;
    const contextRequests = [], occupancyRequests = [];
    await page.route("**/*", async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      if (!origin && url.pathname === "/api/vision/v1/rooms/resolve") {
        const binding = roomBindings.bindings.find(item => item.map.map_id === url.searchParams.get("map_id") && item.map.revision === url.searchParams.get("revision"));
        return route.fulfill({json: {room: binding?.room ?? null, ambiguous: false}});
      }
      if (!origin && url.pathname === "/api/vision/v1/rooms/context") {
        contextRequests.push(req.url());
        if (roomContextGate) {
          const gate = roomContextGate;
          roomContextGate = null;
          gate.entered();
          await gate.release;
        }
        const room = Object.fromEntries(["building_id", "level_id", "room_id"].map(key => [key, url.searchParams.get(key)]));
        const bindings = roomBindings.bindings.filter(item => Object.keys(room).every(key => item.room[key] === room[key]));
        const space = sharedRoom ? {space_id: "salon-space", revision: "s1", sha256: "e".repeat(64)} : null;
        const sources = bindings.flatMap(binding => {
          const summary = mapSummaries.find(item => item.map_id === binding.map.map_id && item.revision === binding.map.revision && item.sha256 === binding.map.sha256);
          return summary ? [{reference:binding.map, summary, binding, preferred:true, registration_status:"pending"}] : [];
        });
        const cameraProfiles = room.room_id === "salon" ? [
          {id:"profile-salon-history",revision:1,room,template_id:"salon-natural",scope_status:"scoped"},
          {id:"profile-salon-current",revision:2,room,template_id:"salon-natural",scope_status:"scoped"},
          {id:"profile-other-template",revision:1,room,template_id:"other-template",scope_status:"scoped"},
          {id:"profile-unverified",revision:3,room:null,template_id:"salon-natural",scope_status:"unverified"},
        ].map(profile => ({...profile,room_id:"salon",status:"committed",results:[{source_id:"xiaomi",modality:"rgb",status:"validated"}]})) : [];
        return route.fulfill({json:{schema_version:1,context_revision:`fixture-${roomBindings.revision}-${sharedRoom}`, room,
          locations,binding_revision:roomBindings.revision,bindings,source_refs:sources,shared_space_ref:space,
          shared_space_status:sharedRoom?"qualified":"pending",shared_space_candidates:[],registrations:[],camera_profiles:cameraProfiles,
          semantic_objects:{status:"available",revision:"objects-fixture",count:1,truncated:false,objects:[{object_id:"test-laptop",revision:1,display_name:"Laptop służbowy",category_id:"unknown",placement:null}]},
          robots:[{source_id:"rider",pose:null,pose_status:"unknown"},{source_id:"loona",pose:null,pose_status:"unknown"}],
          readiness:{shared_geometry:sharedRoom,occupancy:sharedRoom,robot_navigation:false,reasons:[]}}});
      }
      if (!origin && url.pathname === "/api/vision/v1/rooms/occupancy") {
        occupancyRequests.push(req.url());
        return route.fulfill({json:{context_revision:url.searchParams.get("context_revision"), shared_space_ref:{space_id:"salon-space",revision:"s1",sha256:"e".repeat(64)},
          status:"qualified",grid:{origin_xy_m:[0,0],cell_m:.1,width:2,height:2,cells:[-1,0,1,2],legend:{"-1":"unknown","0":"free","1":"occupied","2":"conflict"}},
          sources:[{reference:mapRef(mapRecords[0]),status:"included",layer_ids:["vacuum-grid"],free_mask_base64:"Cg==",occupied_mask_base64:"DA==",registration_status:"registered"}],reason:null}});
      }
      if (!origin && req.url() === base + "/api/vision/v1/room-map-bindings") {
        if (req.method() === "PUT") {
          const change = req.postDataJSON();
          if (bindingConflict) { bindingConflict = false; return route.fulfill({status: 409}); }
          assert.equal(change.expected_revision, roomBindings.revision);
          roomBindings = {revision: roomBindings.revision + 1, bindings: change.bindings};
        }
        return route.fulfill({json: roomBindings});
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/objects")) {
        const path = new URL(req.url()).pathname.split("/api/vision/v1")[1];
        const record = {object_id:"test-laptop",display_id:"OBJ-01",display_name:"Laptop służbowy",category_id:"unknown",aliases:[],
          building_id:"building-1",level_id:"level-1",room_id:"salon",mobility:"movable",state:"active",revision:1,created_ms:123,updated_ms:123,merged_into:null,current_placement:null};
        if (path === "/objects/categories") return route.fulfill({json:{categories:[{category_id:"unknown",labels:{pl:"Nieznany",en:"Unknown",de:"Unbekannt"},status:"active"}]}});
        if (path === "/objects") return route.fulfill({json:{objects:[record],next_cursor:null}});
        if (path === "/objects/test-laptop") return route.fulfill({json:record});
        if (path === "/objects/test-laptop/history") return route.fulfill({json:{events:[],next_cursor:null}});
        if (path === "/objects/test-laptop/memory") return route.fulfill({json:{
          memory_version:2, object_id:"test-laptop",name:"Laptop służbowy",assigned_room:"Salon",last_seen_room:"Salon",
          updated_at:123,confirmed_at:1800000001000,last_seen_at:1800000001000,captured_ms:123,capture_clock:"session_relative",
          source_id:"quest",source_name:"Meta Quest 3",status:"conflict",observed_at:null,
          room_conflict:true,room_capture_latest_in_clock:false,room_candidates:[
            {building_id:"b",level_id:"l",room_id:"salon",name:"Salon"},
            {building_id:"b",level_id:"l",room_id:"bed",name:"Sypialnia"}
          ]
        }});
        if (path === "/objects/proposals") return route.fulfill({json:{proposals:[],next_cursor:null}});
        throw Error("Unexpected object request "+path);
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/observations?")) {
        assert.equal(req.method(),"GET");
        return route.fulfill({json:{observations:[{observation_id:"ob1",decision_id:"d1",object_id:"test-laptop",association_status:"confirmed",
          catalog_revision:1,created_ms:1800000001000,
          observed_room:{building_id:"b",level_id:"l",room_id:"salon"},
          room_context:{name:"Salon",snapshot:{revision:7,bindings:[{map:{map_id:"quest",revision:"r1",sha256:"a".repeat(64)},binding_state:"historical"}]}},
          evidence:{frame_ref:{source_id:"quest",device_id:"disconnected-device",sequence:1}}}]}});
      }
      if (!origin && req.url() === base + "/api/vision/v1/locations") {
        if (req.method() === "PUT") {
          const change = req.postDataJSON();
          assert.deepEqual(change.expected, locations);
          locations = change.updated;
        }
        return route.fulfill({json: locations});
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/usb-rgb-ir/")) {
        const name = new URL(req.url()).pathname.split("/usb-rgb-ir/")[1];
        if (name === "status") return route.fulfill({ json: usbStatus });
        if (name === "devices") {
          usbInventoryReads.push(new URL(req.url()).search);
          if (usbDiscoveryGate) await usbDiscoveryGate;
          if (staleUsbRead) {
            const gate = staleUsbRead;
            staleUsbRead = null;
            const before = usbState();
            gate.entered();
            await gate.release;
            return route.fulfill({ json: before });
          }
          return route.fulfill({ json: usbState() });
        }
        if (name === "preview") {
          usbEnabled = req.postDataJSON().enabled;
          if (!usbEnabled) usbStreaming = false;
          usbPower.push(usbEnabled);
          return route.fulfill({ json: usbState() });
        }
        if (name === "preview.mjpg") {
          usbPreviewReads.push(req.url());
          return route.fulfill({ contentType: "image/png", body: Buffer.from(img43.split(",")[1], "base64") });
        }
        if (name === "calibration/status") return route.fulfill({ json: opticalStatus });
        if (name === "calibration/profiles") return route.fulfill({ json: { profiles: [] } });
        const body = req.postDataJSON();
        if (name === "start") {
          assert.deepEqual(body, { mode: "shared", profile: "native", fps: 10, ttl_seconds: 300 });
          usbStarts.push(body.profile);
          usbStatus = { state: "running", session_id: usbSession, capture_status: "pair_valid", statistics: { valid_pairs: 1, rejected_pairs: 0, fps: 5, skew_p50_ms: 10, skew_p95_ms: 12 } };
          return route.fulfill({ json: { ...usbStatus, view_key: "c".repeat(32) } });
        }
        assert.equal(body.session_id, usbSession);
        if (name === "stop") {
          usbStatus = { state: "stopped", session_id: usbSession };
          return route.fulfill({ json: usbStatus });
        }
        if (name === "calibration/begin") {
          assert.equal(body.square_mm, 22);
          opticalStatus = { ...opticalStatus, session_id: usbSession };
          return route.fulfill({ json: opticalStatus });
        }
        if (name === "calibration/sample") {
          opticalStatus = { ...opticalStatus, fit_poses: 1, rgb_coverage: [4], ir_coverage: [4], quality: { code: "accepted" } };
          return route.fulfill({ json: opticalStatus });
        }
        return route.fulfill({ status: 422 });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/environment-readiness") {
        assert.equal(req.method(), "GET");
        return route.fulfill({ json: { version:1, source_id:"quest", session_id:"env-session", tracking_epoch:"epoch", sequence:6,
          geometry:environmentMode === "registered" ? "ready" : "pending", qualification:"unverified", map:"unqualified",
          reasons:environmentMode === "registered" ? ["external_qualification_required"] : ["clock_unverified"],
          reference_measurement_available:environmentMode !== "pending", native_reference_available:environmentMode !== "pending",
          registered_reference_available:environmentMode === "registered" } });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/environment-reference") {
        frozenMode = environmentMode;
        assert.deepEqual(req.postDataJSON(), {session_id:"env-session", tracking_epoch:"epoch", mode:frozenMode});
        return route.fulfill({ json: { reference_id:referenceId, session_id:"env-session", tracking_epoch:"epoch", sequence:7,
          width:320, height:180, rgb:img, geometry_sha256:geometryDigest, mode:frozenMode } });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/environment-measure") {
        assert.deepEqual(req.postDataJSON(), {reference_id:referenceId, geometry_sha256:geometryDigest,
          calibration:{calibration_id:"external-cal",source_id:"quest",width:320,height:180,
            calibration:{intrinsics:{fx:250,fy:250,cx:160,cy:90},depth_aligned:true},invalid_depth_mm:[]},
          reference:{reference_m:1.75,roi:[10,20,60,55]}});
        const native = frozenMode === "native";
        return route.fulfill({ json:{status:"measured",physical_qualification:"unverified",coverage:0.9,mae_m:0.024,p95_abs_error_m:0.035,
          mode:frozenMode, reference_id:referenceId,session_id:"env-session",tracking_epoch:"epoch",sequence:7,geometry_sha256:geometryDigest,
          native_depth_sha256:native ? "a".repeat(64) : null,native_calibration_sha256:native ? "c".repeat(64) : null,
          registered_depth_sha256:native ? null : "a".repeat(64),registered_calibration_sha256:native ? null : "c".repeat(64),
          rgb_sha256:native ? null : "d".repeat(64)} });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/environment-project") {
        assert.deepEqual(req.postDataJSON(), projectionRequest);
        return route.fulfill({ json:{session_id:"env-session",tracking_epoch:"epoch",sequence:7,geometry_sha256:geometryDigest,
          external_evidence_sha256:projectionRequest.evidence_sha256,
          observation:{status:"unknown",reason:"map_registration_unverified",origin:"measured",map_id:"room",map_revision:"r2",map_sha256:"b".repeat(64),region:null},
          shared_observation:null} });
      }
      if (!origin && req.url() === base + "/api/vision/v1/maps/registration") {
        assert.equal(req.method(), "POST");
        assert.equal(req.headers()["content-type"], "application/json");
        assert.equal(req.postDataJSON().version, 1);
        return route.fulfill({ json: {
          version: 1, method: "sim2_diagnostic", status: "pending", reason: "metric_basis_unverified",
          request_sha256: "f".repeat(64), rotation: [[1, 0], [0, 1]], translation_m: [2, 1], scale: 0.05,
          fit: { residuals_m: [0.01, 0.02, 0.03, 0.04], median_m: 0.025, max_m: 0.04 },
          check: { residuals_m: [0.06, 0.02, 0.03], median_m: 0.03, max_m: 0.06 },
        } });
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/reconstruction/history?")) {
        const sessions = [...scanSessions.values()];
        const attempts = sessions.flatMap(session => session.sources.filter(source => source.bundle).map(source => ({
          session_id: session.session_id, parent_session_id: null, status: session.status,
          created_ms: session.created_ms, updated_ms: session.updated_ms,
          capture_id: source.bundle.capture_id, attempt_id: source.bundle.attempt_id,
          transfer_status: source.bundle.status, manifest_sha256: source.bundle.manifest_sha256,
          modality_counts: {scene: {total: 1, verified: 1}}, artifacts_total: 1, artifacts_verified: 1,
          bytes_total: 100, bytes_received: 100, map: source.bundle.map, completeness: {}
        })));
        return route.fulfill({ json: {schema_version: 1, sessions, attempts, results: [], offset: 0, limit: 250, total: 0, damaged: 0} });
      }
      if (!origin && req.url() === base + "/api/vision/v1/reconstruction/captures/capture-test") {
        const capture_id = "capture-test";
        assert.equal(req.method(), "GET");
        return route.fulfill({ json: {capture_id, status: "not_built"} });
      }
      if (!origin && req.url() === base + "/api/vision/v1/reconstruction/captures/capture-test/build") {
        const capture_id = "capture-test";
        assert.equal(req.method(), "POST");
        assert.deepEqual(req.postDataJSON(), {});
        return route.fulfill({ json: {capture_id, result_id:"result-test", status:"pending",
          qualification:{geometry:"pending", color:"unavailable", shared_space:"pending", navigation:"unavailable",
            reasons:["depth_timestamp_unknown"]}, observations:{accepted:1,rejected:2},
          counts:{points:10,triangles:2,colored_vertices:0},artifacts:[]} });
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/scans")) {
        const url = new URL(req.url());
        const [id, command] = url.pathname.substring("/api/vision/v1/scans".length).split("/").filter(Boolean);
        scanRequests.push([req.method(), url.pathname, url.search]);
        if (id === "quest-pairing" && command === "requests") return route.fulfill({json: {requests: [
          {request_id: "a".repeat(32), device: "native", created_ms: 1000, expires_ms: 61000}
        ]}});
        if (id === "quest-pairing" && command === "approve") {
          assert.equal(req.postDataJSON().request_id, "a".repeat(32));
          assert(scanSessions.has(req.postDataJSON().session_id));
          return route.fulfill({json: {status: "approved"}});
        }
        if (!id && req.method() === "GET") return route.fulfill({ json: { sessions: [...scanSessions.values()] } });
        if (!id && req.method() === "POST") {
          const { session_id, label, sources, contributions, building_id, level_id, room_id, scan_profile } = req.postDataJSON();
          const session = { schema_version: 1, session_id, label, status: "open", created_ms: 1, updated_ms: 1, building_id, level_id, room_id,
            sources: sources.map(source => ({ source, status: "waiting", error: null, map: null, input_map: null,
              layer_count: null, sample_count: null, point_count: null, input_kind: source === "usb" ? "reconstruction" : "map",
              capture_available: false })) };
          if (scan_profile === "quest_comprehensive") {
            assert.equal(building_id, "building-1");
            assert.equal(level_id, "level-1");
            assert.equal(room_id, "salon");
            assert.deepEqual(sources, ["quest"]);
            session.scan_profile = scan_profile;
            Object.assign(session.sources[0], {capabilities:["chunk_transfer","map_upload"], capture_status:"waiting"});
          }
          if (label === "Direct scan") {
            assert.equal(building_id, "building-1");
            assert.equal(level_id, "level-1");
            assert.equal(room_id, "salon");
            assert.deepEqual(contributions, {usb: "observation"});
            const quest = session.sources.find(source => source.source === "quest");
            Object.assign(quest, {contribution: "geometry", capabilities: ["map_upload", "chunk_transfer", "progress"], capture_status: "waiting"});
            const usb = session.sources.find(source => source.source === "usb");
            Object.assign(usb, {contribution: "observation", capabilities: ["evidence_upload"], input_kind: "evidence", capture_status: "waiting"});
          }
          scanSessions.set(session_id, session);
          return route.fulfill({ json: session });
        }
        const session = scanSessions.get(id);
        if (!session) return route.fulfill({ status: 404 });
        if (command === "preview" && req.method() === "GET") return route.fulfill({json: mapRecords[1]});
        if (req.method() === "GET") return route.fulfill({ json: session });
        if (command === "transfer-token") {
          assert.deepEqual(req.postDataJSON(), {source: "quest"});
          return route.fulfill({json: {token: "test-pairing-token", expires_ms: Date.now() + 60000}});
        }
        assert.equal(req.method(), "POST");
        if (command === "map") {
          const source = session.sources.find(item => item.source === url.searchParams.get("source"));
          assert(source);
          assert.equal(req.headers()["content-type"], "application/json");
          assert.equal(req.postDataJSON().schema_version, 1, "raw neutral document");
          if (source.source === "quest" && failQuestUpload) {
            failQuestUpload = false; source.status = "failed"; source.error = "invalid_scan_map";
            return route.fulfill({ status: 422 });
          }
          source.status = "ready"; source.error = null; source.layer_count = source.source === "h40" ? 1 : 6;
          source.input_map = mapRef(source.source === "h40" ? mapRecords[0] : mapRecords[1]);
        } else if (command === "reconstruction") {
          assert.equal(req.headers()["content-type"], "application/x-ndjson");
          assert.equal(req.postData(), '{"sample":1}\n{"sample":2}\n');
          const source = session.sources.find(item => item.source === "usb");
          source.status = "ready"; source.layer_count = 1; source.sample_count = 2; source.point_count = 5;
        } else if (command === "finish") {
          assert(session.sources.every(item => item.status === "ready" || item.status === "published"));
          if (session.label === "Revision conflict") {
            session.status = "finalizing";
            session.sources[0].error = "map_revision_conflict";
            return route.fulfill({ status: 409 });
          }
          if (interruptFinish) {
            interruptFinish = false; session.status = "finalizing";
            return route.fulfill({ status: 503 });
          }
          session.status = "finished";
          session.sources.forEach(source => {
            source.status = "published";
            source.map = mapRef(source.source === "h40" ? mapRecords[0] : mapRecords[1]);
          });
        } else if (command === "cancel") session.status = "cancelled";
        else throw Error("Unexpected scan command " + command);
        return route.fulfill({ json: session });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/devices") {
        assert.equal(req.method(), "GET");
        wifiInventoryChecks++;
        return route.fulfill({ json: [{ entity_id: "vacuum.h40", name: "H40" }, { entity_id: "light.test", name: "Lamp" }] });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/devices/vacuum.h40/map/spatial") {
        assert.equal(req.method(), "GET");
        if (failVacuumImport) { failVacuumImport = false; return route.fulfill({ status: 409 }); }
        return route.fulfill({ json: mapRecords[0].document });
      }
      if (!origin && req.url().startsWith(base + "/api/vision/v1/maps")) {
        assert.equal(req.method(), "GET", "map browser must be read-only");
        mapRequests.push(req.url());
        if (req.url() === base + "/api/vision/v1/maps") {
          if (mapMode === "failed") return route.fulfill({ status: 503 });
          return route.fulfill({ json: { maps: mapMode === "empty" ? [] : mapSummaries } });
        }
        const record = mapRecords.find(({ document }) =>
          req.url() === base + "/api/vision/v1/maps/" + document.map_id + "/" + document.revision);
        if (!record || failMapDetail) return route.fulfill({ status: 403 });
        if (invalidMapDetail) return route.fulfill({ json: {
          ...record, document: { ...record.document, sources: [{ source_id: "unknown", revision: "other" }] },
        } });
        return route.fulfill({ json: record });
      }
      if (!origin && req.url() === base + "/api/vision/v1/stereo-config") {
        assert.equal(req.method(), "PUT");
        assert.deepEqual(req.postDataJSON(), { backend: "cuda", disparities: 128, paths: 8 });
        status.stereo = { requested: "cuda", library_configured: true, cuda_disparities: 128, cuda_paths: 8 };
        return route.fulfill({ json: status.stereo });
      }
      if (!origin && req.url() === base + "/api/vision/v1/live-profile") {
        assert.equal(req.method(), "PUT");
        const { source, profile } = req.postDataJSON();
        if (profile === "inherit") delete status.live_profiles[source];
        else status.live_profiles[source] = profile;
        return route.fulfill({ json: status.live_profiles });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/camera-previews") {
        scans.push("xiaomi");
        if (staleWifiRead) {
          const gate = staleWifiRead;
          staleWifiRead = null;
          const before = wifiState();
          gate.entered();
          await gate.release;
          return route.fulfill({ json: before });
        }
        return route.fulfill({
          json: wifiState(),
        });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/devices/switch.camera/power") {
        if (failWifiPower) return route.fulfill({ status: 503 });
        wifiEnabled = req.postDataJSON().state === "on";
        if (!wifiEnabled) sharedPreviewActive = false;
        return route.fulfill({ json: { ok: true } });
      }
      if (!origin && robotControlsAvailable && new URL(req.url()).pathname === "/api/v1/rider/camera/power") {
        assert.equal(req.method(), "GET");
        return route.fulfill({ json: { available: true, enabled: true, streaming: true, reason: "live", controllable: false } });
      }
      if (!origin && robotControlsAvailable && req.url() === base + "/api/loona/v1/camera/control") {
        assert.equal(req.method(), "GET");
        return route.fulfill({ json: { available: true, enabled: true, streaming: true, reason: "live", controllable: true,
          reservation_generation: 2, media_id: loonaId, frame_age_seconds: 0.1,
          controls: { camera: true, microphone: true, voice_interaction: true, ai_draw: true } } });
      }
      if (!origin && req.url() === base + "/api/v1/rider/camera/pipeline") {
        scans.push("rider");
        return route.fulfill({ json: { supported: robotsActive || robotsAvailable, state: robotsActive ? "active" : "idle", camera_session: "test" } });
      }
      if (!origin && req.url() === base + "/api/loona/v1/status") {
        scans.push("loona");
        return route.fulfill({ json: { ...(robotsAvailable ? {readings: {age_seconds: 1, time: new Date().toISOString()}} : {}), media: { id: loonaId, phase: robotsActive ? "connected" : "idle", frame_age_seconds: 0.1 } } });
      }
      if (!origin && [base + "/api/v1/rider/camera/vision-preview", base + `/api/loona/v1/media/${loonaId}/stream.mjpg`].includes(new URL(req.url()).origin + new URL(req.url()).pathname)) {
        assert.equal(req.method(), "GET");
        const rider = new URL(req.url()).pathname.endsWith("/vision-preview");
        if (rider && failRiderSnapshot) return route.fulfill({ status: 503 });
        return route.fulfill({ contentType: "image/png", body: Buffer.from((rider ? img43 : img).split(",")[1], "base64") });
      }
      if (
        !origin &&
        req.url().startsWith(
          base + "/api/v1/smart-home/devices/switch.camera/camera-analysis/live",
        )
      ) {
        previewRequests.push(req.url());
        if (!req.url().includes("existing_only")) sharedPreviewActive = true;
        return route.fulfill({
          contentType: "image/png",
          body: Buffer.from(img.split(",")[1], "base64"),
        });
      }
      if (req.url() === base + "/")
        return route.fulfill({
          contentType: "text/html",
          body: '<!doctype html><meta charset="utf-8"/><div id="app"></div>',
        });
      if (!origin && req.url() === base + "/api/vision/v1/quest/control") {
        assert.equal(req.method(), "PUT");
        assert.deepEqual(req.postDataJSON(), { rgb: false, depth: false, pose: false, expected_revision: 10 });
        return route.fulfill({ json: { ...questProviderState.control, revision: 11, state: "stopping" } });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/status") {
        return questProviderState ? route.fulfill({ json: questProviderState }) : route.fulfill({ status: questProviderError });
      }
      if (!origin && req.url() === base + "/api/vision/v1/quest/profile") {
        assert.equal(req.method(), "PUT");
        assert.deepEqual(req.postDataJSON(), { session_id: "passive-quest", profile: "stereo_1280" });
        return route.fulfill({ json: { ...questProviderState, requested_profile: "stereo_1280" } });
      }
      if (!origin && req.url() === base + "/api/vision/v1/camera-previews") {
        assert.equal(req.method(), "GET");
        if (usbStatus.state === "running") return route.fulfill({ json: { frames: [{ ...mock({ source_id:"rgbd", session_id: usbSession, sequence: ++seq, profile:"hog", rgb:"frame" }, img43), depth_kind: "none", images: { rgb: img43, ir: img43 } }] } });
        const cached = { frames: (passivePreviews || duplicatePairedPreviews) ? ["quest", "rgbd"].map(source_id => {
          const frame = mock({ source_id, session_id: (duplicatePairedPreviews ? "remote-" : "passive-") + source_id, sequence: ++seq, profile: "hog", rgb: "frame" }, img);
          if (source_id === "quest" && questDepth !== "stereo") {
            frame.depth_kind = questDepth;
            frame.diagnostics = { elapsed_ms: 2, inference_ms: 1, skew_ms: 0, device: "cpu" };
            if (questDepth === "none") delete frame.images.depth;
          }
          if (source_id === "quest" && questEnvironment) {
            frame.quest_profile = "environment";
            frame.profile = "raw";
            frame.objects = [];
            frame.depth_kind = "none";
            frame.images = { environment_depth: img };
            frame.captured_ms = null;
            frame.environment_observation = { version: 1, source_id: "quest", scope: "operator", session_id: frame.session_id,
              sequence: frame.sequence, tracking_epoch: "epoch", map_status: "unqualified", depth: { valid: true, fresh: true,
                width: 100, height: 100, encoding: "float32-le-meters", valid_fraction: .75, legend: { near: 0, far: 5 },
                timestamp: { ns: "9007199254740993", clock_domain: "device", kind: "sample" } } };
          }
          return frame;
        }) : [] };
        if (passivePreviewGate) await passivePreviewGate;
        return route.fulfill({ json: cached });
      }
      if (
        ![
          base + "/api/vision/v1/status",
          base + "/api/vision/v1/analyze",
          base + "/api/vision/v1/view",
        ].includes(req.url())
      )
        return route.abort();
      if (!origin && req.url() === base + "/api/vision/v1/view") {
        const code = req.headers()["x-vision-view"];
        if (code === "c".repeat(32)) return route.fulfill({ json: { ...mock({ source_id:"rgbd", session_id: usbSession, sequence: ++seq, profile:"hog", rgb:"frame" }, img43), depth_kind: "none", images: { rgb: img43, ir: img43 } } });
        const source =
          code === "a".repeat(32)
            ? "quest"
            : code === "b".repeat(32)
              ? "rgbd"
              : null;
        if (!source || (source === "quest" && disconnectQuest))
          return route.fulfill({
            status: 404,
            json: { detail: "view_inactive" },
          });
        return route.fulfill({
          json: mock(
            {
              source_id: source,
              session_id: "remote-" + source,
              sequence: freezeDepth && source === "rgbd" ? seq : ++seq,
              profile: "hog",
              rgb: "frame",
            },
            img,
          ),
        });
      }
      const body = req.postDataJSON();
      if (body) requests.push(body);
      if (fail && body)
        return route.fulfill({
          status: 422,
          json: { detail: "invalid_packet" },
        });
      if (origin) {
        const response = await route.fetch({ maxRedirects: 0 });
        return route.fulfill({ response });
      }
      return route.fulfill({ json: body ? mock(body, img) : status });
    });
    await page.goto(base);
    [img, img43] = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 320;
      return [180, 240].map(height => {
        canvas.height = height;
        canvas.getContext("2d").fillRect(0, 0, 320, height);
        return canvas.toDataURL();
      });
    });
    for (const file of bundle.outputFiles) {
      if (file.path.endsWith(".css"))
        await page.addStyleTag({ content: file.text });
      else await page.addScriptTag({ content: file.text });
    }
    const click = (name) =>
      page.getByRole("button", { name, exact: true }).first().click();
    const source = (id) => page.locator('[data-source="' + id + '"]').click();
    const layer = (id) =>
      page
        .locator('[data-layer="' + id + '"]')
        .first()
        .click();
    await page.getByText("Oczekiwanie na obraz z panelu").waitFor();
    assert.equal(requests.length, 0);
    assert.equal(await page.locator("[data-slot]").count(), 0);
    let mapsAfterCalibration = 0;
    if (!origin) {
      await click("Pomieszczenia");
      await click("Ustawienia i diagnostyka");
      await click("Kalibracja kamer");
      await page.getByRole("button", { name: "USB · wzornik i optyka", exact: true }).click();
      const usb = page.locator("section").filter({ has: page.getByRole("heading", { name: "USB RGB–IR · kamera i kalibracja", exact: true }) }).last();
      assert.equal(await page.getByRole("button", { name: "Kalibracja kamer", exact: true }).getAttribute("aria-pressed"), "true");
      await usb.getByRole("button", { name: "Uruchom RGB/IR" }).click();
      await usb.getByRole("img", { name: "RGB", exact: true }).waitFor();
      await usb.getByRole("img", { name: "IR", exact: true }).waitFor();
      await usb.getByRole("button", { name: "Rozpocznij pomiar" }).click();
      await usb.getByRole("button", { name: "Dodaj pozę planszy" }).click();
      await usb.getByText("Pozy planszy 1/10", { exact: false }).waitFor();
      assert(await usb.getByRole("button", { name: "Dopasuj profil" }).isDisabled());
      await usb.getByRole("button", { name: "Zatrzymaj RGB/IR" }).click();
      await usb.getByText("stopped", { exact: false }).waitFor();
      await page.getByRole("button", { name: "Na żywo", exact: true }).click();
      await page.locator("[data-live=rgbd]").waitFor({ state: "detached" });
      mapsAfterCalibration = mapRequests.length;
      console.log("USB RGB/IR workspace OK: scoped view, paired images, guided progress and stop");
    }
    await page.getByLabel("Tylko dostępne").uncheck();
    assert.equal(await page.locator("[data-slot]").count(), 7);
    await page.getByText("Ustawienia kamer i połączenia prywatne", { exact: true }).click();
    if (!origin) {
      const catalogBeforeStereo = catalogChecks;
      await page.getByLabel("Backend głębi").selectOption("cuda");
      await page.getByLabel("Zakres dysparycji CUDA (px)").selectOption("128");
      await page.getByLabel("Liczba kierunków SGM").selectOption("8");
      await page.getByRole("button", { name: "Zastosuj ustawienia głębi" }).click();
      await page.getByText("Ustawienia zastosowane do sesji API").waitFor();
      assert.equal(catalogChecks, catalogBeforeStereo, "stereo config does not refresh camera catalog");
      assert.equal(await page.evaluate(() => !!window.cameraImage), false);
      for (const [source, profile] of [
        ["default", "raw"],
        ["xiaomi", "hog"],
        ["xiaomi", "inherit"],
        ["default", "provider"],
      ]) {
        if (source !== "default") {
          const settings = page.locator(`[data-slot=${source}] [data-camera-settings]`);
          if (await settings.getAttribute("aria-pressed") !== "true") await settings.click();
        }
        await page
          .locator("[data-profile=" + source + "]")
          .selectOption(profile);
        await page.waitForFunction(
          ([s, v]) =>
            document.querySelector("[data-profile=" + s + "]").value === v,
          [source, profile],
        );
      }
      assert.equal(await page.evaluate(() => !!window.cameraImage), false);
      assert.equal(previewRequests.length, 0);
      robotsAvailable = true;
      await click("Odśwież kamery");
      const availableRobots = page.locator("[data-camera-column=native-rider], [data-camera-column=native-loona]");
      await availableRobots.getByText("Dostępna · wyłączona").first().waitFor();
      assert.equal(await availableRobots.getByText("Dostępna · wyłączona").count(), 2);
      assert.equal(await availableRobots.getByRole("link", { name: /Otwórz panel/ }).count(), 2);
      assert.equal(await availableRobots.locator("img").count(), 0);
      await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && !button.disabled));
      robotsAvailable = false;
      scans.length = 0;
      sharedPreviewActive = true;
      robotsActive = true;
      let releaseUsbDiscovery;
      usbDiscoveryGate = new Promise(resolve => { releaseUsbDiscovery = resolve; });
      try {
        await click("Odśwież kamery");
        await page.getByRole("heading", { name: "Aktywne podglądy · 3" }).waitFor({ timeout: 5000 });
        await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && !button.disabled), undefined, { timeout: 5000 });
      } finally {
        releaseUsbDiscovery();
        usbDiscoveryGate = null;
      }
      assert.deepEqual([...new Set(scans)].sort(), ["loona", "rider", "xiaomi"]);
      assert.equal(await page.locator("[data-live] img:visible").count(), 3);
      assert.equal(previewRequests.length, 1);
      const discoveryCount = scans.length;
      const statusCount = catalogChecks;
      await page.waitForTimeout(16000);
      assert.equal(scans.length, discoveryCount, "no periodic device discovery");
      assert.equal(catalogChecks, statusCount, "no periodic catalog refresh");
      assert.equal(previewRequests.length, 1, "camera image stays attached");
      assert.equal(new URL(previewRequests[0]).searchParams.get("existing_only"), "true");
      const originalIdentity = await page.evaluate(() => window.cameraIdentity.xiaomi);
      assert.equal(originalIdentity.deviceId, "wifi-switch.camera");
      assert.ok(originalIdentity.transportEpoch);
      await click("Odśwież kamery");
      await page.waitForFunction(previous => {
        const src = document.querySelector("[data-slot=xiaomi] img")?.src;
        return !!src && src !== previous;
      }, previewRequests[0]);
      await page.getByRole("heading", { name: "Aktywne podglądy · 3" }).waitFor();
      assert.equal(previewRequests.length, 2, "manual refresh reopens a completed native stream");
      assert.notEqual(previewRequests[1], previewRequests[0]);
      await page.waitForFunction(epoch => {
        const current = window.cameraIdentity.xiaomi.transportEpoch;
        return !!current && current !== epoch;
      }, originalIdentity.transportEpoch);
      assert.equal(await page.evaluate(() => window.cameraIdentity.xiaomi.deviceId), originalIdentity.deviceId);
      // Different source aspect ratios, raw/analysis changes and signal loss
      // must preserve even the second row's position.
      await page.setViewportSize({ width: 1080, height: 960 });
      await page.evaluate(() => window.scrollTo(0, 0));
      const viewport = id => page.locator(`[data-slot=${id}] [data-preview-viewport]`);
      const cameraIds = ["xiaomi", "rider", "loona"];
      const geometry = () => Promise.all(cameraIds.map(id => viewport(id).boundingBox()));
      let initialGeometry = await geometry();
      const near = (a, b, message) => assert(Math.abs(a - b) < 0.6, `${message}: ${a} / ${b}`);
      for (const rect of initialGeometry) {
        near(rect.width, initialGeometry[0].width, "common viewport width");
        near(rect.height, initialGeometry[0].height, "common viewport height");
      }
      near(initialGeometry[0].y, initialGeometry[1].y, "same row alignment");
      assert(initialGeometry[2].y > initialGeometry[0].y);
      const assertGeometry = async () => {
        const current = await geometry();
        current.forEach((rect, index) => {
          for (const key of ["x", "y", "width", "height"])
            near(rect[key], initialGeometry[index][key], `${cameraIds[index]} stable ${key}`);
        });
      };
      const xiaomiFrame = mock({ source_id: "xiaomi", session_id: "native-wifi", sequence: 1, profile: "hog", rgb: "frame" }, img);
      const riderFrame = { ...mock({ source_id: "rider", session_id: "native-rider", sequence: 1, profile: "hog", rgb: "frame" }, img43), height: 240 };
      await page.evaluate(([xiaomi, rider]) => {
        window.cameraResults.xiaomi(xiaomi);
        window.cameraResults.rider(rider);
      }, [xiaomiFrame, riderFrame]);
      await page.locator("[data-slot=xiaomi][data-effective=hog] [data-frame-image]").waitFor();
      await page.locator("[data-slot=rider][data-effective=hog] [data-frame-image]").waitFor();
      await assertGeometry();
      const fitted = await viewport("rider").locator("[data-frame-image]").boundingBox();
      near(fitted.width / fitted.height, 4 / 3, "undistorted Rider image");
      near(fitted.height, initialGeometry[1].height, "full camera field visible");
      const box = await viewport("rider").locator("[data-moving]").boundingBox();
      near(box.x, fitted.x + fitted.width * 32 / 320, "overlay aligned with image");
      near(box.y, fitted.y + fitted.height * 45 / 240, "overlay aligned with image");

      const manyObjects = { ...riderFrame, sequence: 2, objects: Array.from({ length: 14 }, (_, i) => ({
        ...riderFrame.objects[0], track_id: 14 - i, label: `object ${14 - i}`, score: .9 - i * .04,
      })) };
      await page.evaluate(frame => window.cameraResults.rider(frame), manyObjects);
      await page.locator("[data-slot=rider] [data-camera-objects]").getByText("Obiekty · 14").waitFor();
      await page.locator("[data-slot=rider] [data-camera-objects]").click();
      const riderDetails = page.locator("[data-camera-details=rider]");
      const xiaomiDetails = page.locator("[data-camera-details=xiaomi]");
      const xiaomiSettings = page.locator("[data-slot=xiaomi] [data-camera-settings]");
      const xiaomiObjects = page.locator("[data-slot=xiaomi] [data-camera-objects]");
      const riderObjects = page.locator("[data-slot=rider] [data-camera-objects]");
      const riderSettings = page.locator("[data-slot=rider] [data-camera-settings]");
      if (await xiaomiSettings.getAttribute("aria-pressed") !== "true") await xiaomiSettings.click();
      await xiaomiDetails.locator("[data-profile=xiaomi]").waitFor();
      const browser = riderDetails.locator("[data-object-browser]");
      await browser.waitFor();
      await page.evaluate(() => window.scrollTo(0, 0));
      const [leftCard, rightCard, leftDetails, rightDetails] = await Promise.all([
        page.locator("[data-slot=xiaomi]").boundingBox(), page.locator("[data-slot=rider]").boundingBox(),
        xiaomiDetails.boundingBox(), riderDetails.boundingBox(),
      ]);
      for (const [card, details] of [[leftCard, leftDetails], [rightCard, rightDetails]]) {
        near(card.x, details.x, "details aligned to camera column");
        near(card.width, details.width, "details match camera width");
        assert(details.y > card.y + card.height);
      }
      near(leftDetails.y, rightDetails.y, "details start on the same row");
      assert.equal(await page.locator("[data-camera-details] button[aria-pressed]").count(), 0);
      await xiaomiObjects.click();
      await xiaomiDetails.locator("[data-object-browser]").waitFor();
      assert.equal(await riderObjects.getAttribute("aria-pressed"), "true");
      await xiaomiSettings.click();
      await xiaomiDetails.locator("[data-profile=xiaomi]").waitFor();
      assert.equal(await browser.isVisible(), true);
      await page.evaluate(() => window.scrollTo(0, 0));
      initialGeometry = await geometry();
      const trackIds = () => browser.locator("[data-track-id]").evaluateAll(rows => rows.map(row => Number(row.dataset.trackId)));
      assert.deepEqual(await trackIds(), [1, 2, 3, 4, 5, 6]);
      const browserHeight = (await browser.boundingBox()).height;
      await browser.getByRole("button", { name: "Następna", exact: true }).click();
      assert.deepEqual(await trackIds(), [7, 8, 9, 10, 11, 12]);
      assert.equal(await browser.getAttribute("data-frozen"), "true");
      await riderSettings.click();
      await riderDetails.locator("[data-profile=rider]").waitFor();
      assert.equal(await xiaomiSettings.getAttribute("aria-pressed"), "true");
      await riderObjects.click();
      assert.equal(await browser.getAttribute("data-frozen"), "true");
      assert.deepEqual(await trackIds(), [7, 8, 9, 10, 11, 12]);
      await riderObjects.click();
      assert.equal(await riderDetails.isVisible(), false);
      assert.equal(await xiaomiDetails.isVisible(), true);
      await riderObjects.click();
      assert.equal(await browser.getAttribute("data-frozen"), "true");
      const fewerObjects = { ...manyObjects, sequence: 3, objects: [manyObjects.objects[13], manyObjects.objects[0]] };
      await page.evaluate(frame => window.cameraResults.rider(frame), fewerObjects);
      await page.locator("[data-slot=rider] [data-camera-objects]").getByText("Obiekty · 2").waitFor();
      assert.deepEqual(await trackIds(), [7, 8, 9, 10, 11, 12]);
      near((await browser.boundingBox()).height, browserHeight, "stable browser height while frozen");
      await browser.getByRole("button", { name: "Wznów listę" }).click();
      assert.deepEqual(await trackIds(), [1, 14]);
      assert.equal(await browser.getAttribute("data-frozen"), "false");
      near((await browser.boundingBox()).height, browserHeight, "stable browser height with fewer objects");
      await browser.getByRole("button", { name: "Wstrzymaj listę" }).click();
      const scrollables = await page.locator("[data-slot], [data-camera-details]").evaluateAll(roots => roots.flatMap(root =>
        [root, ...root.querySelectorAll("*")].filter(element => {
          const overflow = getComputedStyle(element).overflowY;
          return ["auto", "scroll"].includes(overflow) && element.scrollHeight > element.clientHeight + 1;
        }).map(element => element.className)));
      assert.deepEqual(scrollables, [], "no nested vertical scrollbars in live camera wall or object browser");
      await page.evaluate(() => window.scrollTo(0, 0));
      await assertGeometry();
      const resizedRider = { ...riderFrame, sequence: 4, profile: "raw", height: 180, images: { rgb: img }, objects: [] };
      await page.evaluate(frame => window.cameraResults.rider(frame), resizedRider);
      await page.locator("[data-slot=rider][data-effective=raw] [data-frame-image]").waitFor();
      assert.deepEqual(await trackIds(), [1, 14]);
      await browser.getByRole("button", { name: "Wznów listę" }).click();
      await browser.getByText("Brak bieżącej analizy").waitFor();
      near((await browser.boundingBox()).height, browserHeight, "stable browser height without analysis");
      await page.evaluate(() => window.scrollTo(0, 0));
      await assertGeometry();
      await page.evaluate(() => window.cameraResults.rider(null));
      await viewport("rider").locator("[data-frame-image]").waitFor({ state: "detached" });
      await assertGeometry();
      failRiderSnapshot = true;
      await page.locator("[data-live=rider]").waitFor({ state: "detached" });
      await assertGeometry();
      failRiderSnapshot = false;
      await page.locator("[data-live=rider]").waitFor();
      await assertGeometry();
      await page.evaluate(() => window.cameraResults.xiaomi(null));
      await viewport("xiaomi").locator("[data-frame-image]").waitFor({ state: "detached" });
      // A shared analysis temporarily takes ownership from local analysis. If
      // its feed ends, the previous local frame must not reappear indefinitely.
      await page.evaluate(frame => window.cameraResults.xiaomi(frame), xiaomiFrame);
      await viewport("xiaomi").locator("[data-frame-image]").waitFor();
      await page.evaluate(frame => {
        const channel = new BroadcastChannel("venom-vision-live-v1");
        window.sharedAnalysis = channel;
        channel.postMessage({ ...frame, session_id: "shared-wifi", sequence: 2 });
      }, xiaomiFrame);
      await page.waitForFunction(() => !window.cameraResults.xiaomi);
      await page.evaluate(() => {
        window.sharedAnalysis.postMessage({ session_id: "shared-wifi", ended: true });
        window.sharedAnalysis.close();
      });
      await page.waitForFunction(() => !!window.cameraResults.xiaomi);
      await viewport("xiaomi").locator("[data-frame-image]").waitFor({ state: "detached" });
      await page.setViewportSize({ width: 390, height: 960 });
      const [mobileXiaomi, mobileRider] = await Promise.all([viewport("xiaomi").boundingBox(), viewport("rider").boundingBox()]);
      near(mobileXiaomi.x, mobileRider.x, "mobile cameras stack vertically");
      assert(mobileRider.y > mobileXiaomi.y + mobileXiaomi.height);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
      await page.setViewportSize({ width: 1440, height: 960 });
      console.log("Camera viewport OK: equal dimensions, fixed positions, full frame, overlays, raw/processed/lost/recovered");
      console.log("Object browser OK: stable order, fixed height, pagination, frozen results and no nested scrollbars");
      sharedPreviewActive = false;
      usbConnected = true;
      await click("Odśwież kamery");
      await page.getByRole("heading", { name: "Aktywne podglądy · 2" }).waitFor();
      await page.getByText("USB RGB / IR", { exact: true }).first().waitFor();
      assert.equal(await page.locator("[data-slot=rgbd]").getByRole("button", { name: "Uruchom RGB/IR" }).count(), 0);
      await click("Odśwież kamery");
      await page.waitForTimeout(300);
      assert.equal(usbStarts.filter(profile => profile === "preview").length, 0, "discovery never starts hardware");
      assert.equal(await page.getByLabel("Tylko dostępne").isChecked(), false);
      assert(previewRequests.every(url => new URL(url).searchParams.get("existing_only") === "true"));
      const usbCard = page.locator("[data-camera-column=operator-rgbd]");
      await usbCard.getByText("Dostępna · wyłączona").waitFor();
      const usbOld = staleUsbRead = holdRead();
      const wifiBeforeManual = wifiInventoryChecks;
      await click("Odśwież kamery");
      await usbOld.started;
      await usbCard.locator("[data-camera-power]").click();
      await usbCard.getByText("Włączona · brak obrazu").waitFor();
      const usbOldResponse = page.waitForResponse(response => response.url() === base + "/api/vision/v1/usb-rgb-ir/devices?refresh=true");
      usbOld.finish();
      await usbOldResponse;
      await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && !button.disabled));
      assert.equal(await usbCard.locator("article").getAttribute("data-enabled"), "true");
      assert(wifiInventoryChecks > wifiBeforeManual, "manual refresh reloads HA inventory");
      assert.deepEqual(usbPower, [true]);
      usbStreaming = true;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      await usbCard.locator("[data-live=rgbd] img:visible").waitFor();
      assert.equal(usbPreviewReads.length, 1, "raw USB preview works without paired input");
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), {...usbState(),frame_age_seconds: 0.1});
      await page.waitForTimeout(300);
      assert.equal(usbPreviewReads.length, 1, "USB frame age updates do not reopen image");
      usbStreaming = false;
      usbReason = "frame_expired";
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      await usbCard.getByText("Brak świeżych klatek").waitFor();
      assert.equal(await usbCard.locator("[data-live]").count(), 0);
      usbReason = "capture_failed";
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      await usbCard.getByText("Błąd odczytu kamery").waitFor();
      usbReason = undefined;
      await usbCard.locator("[data-camera-power]").click();
      await usbCard.getByText("Dostępna · wyłączona").waitFor();
      assert.deepEqual(usbPower, [true, false]);
      wifiManaged = true;
      const wifiCard = page.locator('[data-camera-column="wifi-switch.camera"]');
      await page.evaluate(state => window.emitProviderState("/api/v1/smart-home/camera-previews/ws", state), wifiState());
      await wifiCard.getByText("Dostępna · wyłączona").waitFor();
      const wifiOld = staleWifiRead = holdRead();
      await click("Odśwież kamery");
      await wifiOld.started;
      await wifiCard.locator("[data-camera-power]").click();
      await wifiCard.getByText("Włączona · brak obrazu").waitFor();
      const wifiOldResponse = page.waitForResponse(response => response.url() === base + "/api/v1/smart-home/camera-previews");
      wifiOld.finish();
      await wifiOldResponse;
      await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && !button.disabled));
      assert.equal(await wifiCard.locator("article").getAttribute("data-enabled"), "true");
      sharedPreviewActive = true;
      await page.evaluate(state => window.emitProviderState("/api/v1/smart-home/camera-previews/ws", state), wifiState());
      await wifiCard.locator("[data-live=xiaomi] img:visible").waitFor();
      failWifiPower = true;
      await wifiCard.locator("[data-camera-power]").click();
      await wifiCard.getByRole("alert").filter({hasText: "Nie można zmienić stanu kamery"}).waitFor();
      assert.equal(await wifiCard.locator("[data-live=xiaomi] img:visible").count(), 1);
      failWifiPower = false;
      await wifiCard.locator("[data-camera-power]").click();
      await wifiCard.getByText("Dostępna · wyłączona").waitFor();
      wifiManaged = false;
      await page.evaluate(state => window.emitProviderState("/api/v1/smart-home/camera-previews/ws", state), wifiState());
      usbEnabled = true;
      usbStreaming = true;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      passivePreviews = true;
      await page.getByRole("heading", { name: "Aktywne podglądy · 4" }).waitFor();
      await page.locator("[data-live=quest]").waitFor();
      const questPreview = page.locator("[data-live=quest]");
      await questPreview.locator("[data-object-distance]").getByText("2.31 m", { exact: true }).waitFor();
      await questPreview.locator("[data-depth-summary]").getByText("3.11 m", { exact: true }).waitFor();
      await questPreview.locator("[data-live-layer]").selectOption("depth");
      await questPreview.locator("[data-depth-legend]").getByText("8+ m", { exact: true }).waitFor();
      await questPreview.getByRole("img", { name: "Głębia", exact: true }).waitFor();
      questDepth = "estimated";
      await questPreview.getByText("Względna mapa głębi AI (bez skali metrycznej)").waitFor();
      assert.equal(await questPreview.locator("[data-object-distance], [data-depth-legend]").count(), 0);
      questDepth = "none";
      await questPreview.getByText("Brak klatki tej warstwy · Głębia").waitFor();
      assert.equal(await questPreview.locator("[data-live-layer]").inputValue(), "depth");
      questDepth = "stereo";
      await questPreview.getByRole("img", { name: "Głębia", exact: true }).waitFor();
      await questPreview.locator("[data-live-layer]").selectOption("right");
      assert.equal(await questPreview.locator("[data-object-distance]").count(), 0);
      await questPreview.locator("[data-live-layer]").selectOption("rgb");
      await page.locator("[data-live=rgbd]").waitFor();
      usbConnected = false;
      await click("Odśwież kamery");
      await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && button.getAttribute("aria-busy") === "false"));
      await page.locator("[data-live=rgbd]").waitFor({ state: "detached" });
      await page.waitForRequest(request => request.url() === base + "/api/vision/v1/camera-previews");
      assert.equal(await page.locator("[data-live=rgbd]").count(), 0, "stale cached analysis cannot restore a disconnected USB preview");
      passivePreviews = false;
      assert.equal(await page.locator("[data-camera-column=operator-rgbd]").count(), 1, "shared slot survives a temporary gap without local USB fallback");
      assert.equal(await page.locator("[data-camera-column=operator-quest]").count(), 1, "remote shared slot survives a temporary gap");
      await page.locator("[data-camera-column=operator-rgbd]").getByText("Kamera odłączona").waitFor();
      await page.getByLabel("Tylko dostępne").check();
      wifiConfigured = false;
      robotsActive = false;
      status.recent_sources = ["quest", "xiaomi"];
      await click("Odśwież kamery");
      await page.getByText("Vision odbiera obraz").first().waitFor();
      await page.getByRole("heading", { name: "Aktywne podglądy · 0" }).waitFor();
      assert.equal(await page.locator("[data-slot]").count(), 2);
      assert.equal(await page.locator("[data-live]").count(), 0);
      status.recent_sources = [];
      await click("Odśwież kamery");
      await page
        .getByText("Vision odbiera obraz")
        .first()
        .waitFor({ state: "detached" });
      await page.getByLabel("Tylko dostępne").uncheck();
      await page.waitForFunction(() => [...document.querySelectorAll("button")].some(button => button.textContent.includes("Odśwież kamery") && !button.disabled));
      const usbBeforeFallback = usbInventoryReads.length;
      const wifiBeforeFallback = wifiInventoryChecks;
      const wifiCache = page.waitForResponse(response => response.url() === base + "/api/v1/smart-home/camera-previews");
      const usbCache = page.waitForResponse(response => response.url() === base + "/api/vision/v1/usb-rgb-ir/devices");
      await page.evaluate(() => window.failProviderSockets());
      await Promise.all([usbCache, wifiCache]);
      assert.deepEqual(usbInventoryReads.slice(usbBeforeFallback), [""], "fallback reads USB cache without discovery");
      assert.equal(wifiInventoryChecks, wifiBeforeFallback, "fallback never reloads HA inventory");
    }
    assert.equal(
      await page.locator("[data-slot=recording], [data-slot] img").count(),
      0,
    );
    await page.locator("[data-slot=quest] [data-camera-settings]").click();
    await page.locator("[data-camera-details=quest]").getByText("Możliwości", { exact: true }).waitFor();
    if (!origin) assert.equal(await page.locator("[data-camera-details=quest]").getByLabel("Backend głębi").inputValue(), "cuda");
    const liveFrame = mock(
      {
        source_id: "rider",
        session_id: "abc",
        sequence: 1,
        profile: "hog",
        rgb: "frame",
      },
      img,
    );
    liveFrame.quality = {
      state: "low_light",
      luma_median: 21,
      enhanced: true,
      rejected: 3,
    };
    await page.evaluate((frame) => {
      window.channel = new BroadcastChannel("venom-vision-live-v1");
      window.channel.postMessage({
        ...frame,
        session_id: "bad-layer",
        images: { ...frame.images, depth: "https://invalid.local/frame" },
      });
      window.channel.postMessage({
        ...frame,
        session_id: "bad-depth",
        depth_kind: "invalid",
      });
      window.channel.postMessage(frame);
    }, liveFrame);
    await page.locator("[data-live=rider] img").waitFor();
    await page.locator("[data-live=rider] [data-camera-objects]").click();
    await page.getByText("słabe światło", { exact: true }).waitFor();
    await page.getByText(/21\/255.*korekcja jasności/).waitFor();
    await page.evaluate(() =>
      window.channel.postMessage({ session_id: "abc", ended: true }),
    );
    await page.getByText("Oczekiwanie na obraz z panelu").waitFor();
    if (!origin) {
      await page.evaluate((frame) => {
        const publish = () => {
          for (const id of ["rider", "loona", "xiaomi", "usb", "rtsp"])
            window.channel.postMessage({
              ...frame,
              source_id: id,
              session_id: "local-" + id,
              sequence: ++frame.sequence,
            });
        };
        publish();
        window.publisher = setInterval(publish, 300);
      }, liveFrame);
      const pair = async (code) => {
        await page.locator("input[name=code]").fill(code);
        await click("Połącz");
      };
      await pair("AAAA ".repeat(8).trim());
      await page.locator("[data-live=quest] img").waitFor();
      await pair("a".repeat(32));
      await page.getByText("Ten kod już dodano.").waitFor();
      await pair("b".repeat(32));
      await page.locator("[data-live=rgbd] img").waitFor();
      assert.equal(await page.locator("[data-live] img").count(), 7);
      usbConnected = true;
      usbEnabled = true;
      usbStreaming = true;
      duplicatePairedPreviews = true;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      await page.locator("[data-live=rgbd]").getByText("USB RGB / IR", { exact: true }).waitFor();
      await page.getByText("Połączenie 1 · quest", { exact: true }).waitFor();
      await page.getByText("Połączenie 2 · USB RGB-D", { exact: true }).waitFor();
      await page.waitForFunction(() => document.querySelectorAll("[data-live]").length === 7);
      assert.equal(await page.locator("[data-live] img:visible").count(), 7);
      duplicatePairedPreviews = false;
      usbConnected = false;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/usb-rgb-ir/ws", state), usbState());
      await page.locator("[data-live=rgbd]").getByText("USB RGB-D", { exact: true }).waitFor();
      await page.locator("[data-live=quest]").getByText("Powiększ").click();
      assert.equal(await page.locator("[data-live]").count(), 1);
      await page.locator("[data-live=quest] select[data-live-layer]").selectOption("right");
      await click("Wszystkie kamery");
      assert.equal(await page.locator("[data-live]").count(), 7);
      const pairedRefresh = page.waitForResponse(response => response.request().headers()["x-vision-view"] === "a".repeat(32));
      await click("Odśwież kamery");
      await pairedRefresh;
      await page.getByRole("heading", { name: "Aktywne podglądy · 7" }).waitFor();
      assert.equal(mapRequests.length, mapsAfterCalibration, "live view does not fetch maps");
      assert(scanRequests.every(([method, path]) => method === "GET" && path === "/api/vision/v1/scans"), "catalogue reads the session list without fetching details");
      const roomHeader = page.locator("[data-room-context]");
      const catalog = async () => { await click("Dane pomiarowe"); await click("Katalog rewizji"); };
      const sourceTab = async name => { if (name === "Kreator skanowania") await click("Skanowanie"); else { await click("Ustawienia i diagnostyka"); await click(name); } };
      const openRevision = async name => {
        await catalog();
        await page.locator("article").filter({hasText:name}).filter({has:page.getByRole("button",{name:"Otwórz mapę",exact:true})})
          .last().getByRole("button",{name:"Otwórz mapę",exact:true}).click();
      };
      await click("Pomieszczenia");
      await catalog();
      await page.getByText("Brak zapisanych map.", { exact: true }).waitFor();
      await sourceTab("Lokalizacje");
      const locationEditor = label => page.locator("section").filter({has:page.getByRole("heading",{name:label,exact:true})}).last();
      await locationEditor("Budynek").getByLabel("Budynek",{exact:true}).selectOption("building-1");
      await locationEditor("Kondygnacja").getByLabel("Kondygnacja",{exact:true}).selectOption("level-1");
      await locationEditor("Pomieszczenie").getByLabel("Pomieszczenie",{exact:true}).selectOption("salon");
      const roomEditor = locationEditor("Pomieszczenie");
      await roomEditor.getByLabel("Zmień nazwę", {exact:true}).fill("Salon główny");
      await roomEditor.getByRole("button", {name:"Zmień nazwę",exact:true}).click();
      page.once("dialog", dialog => dialog.dismiss());
      await click("Dane pomiarowe");
      await page.getByRole("heading",{name:"Pomieszczenie",exact:true}).waitFor();
      page.once("dialog", dialog => dialog.dismiss());
      await click("Ponów");
      assert.equal(await roomEditor.getByLabel("Zmień nazwę",{exact:true}).inputValue(),"Salon główny");
      await click("Zapisz lokalizacje");
      await page.getByText("Zapisano lokalizacje.",{exact:true}).waitFor();
      assert.equal(locations.buildings[1].levels[0].rooms[0].name,"Salon główny");
      await catalog();
      await page.getByText("Brak zapisanych map.",{exact:true}).waitFor();
      mapMode="failed";
      await click("Odśwież mapy");
      await page.getByText("Nie udało się odczytać mapy.",{exact:false}).waitFor();
      mapMode="ready";
      await click("Odśwież mapy");
      await page.locator("article").filter({hasText:"Odkurzacz H40"}).last().waitFor();
      const revisions = page.locator("[data-map-catalogue]");
      await revisions.getByText("Siatka zajętości 2D",{exact:false}).first().waitFor();
      const revisionRows = revisions.locator("article");
      assert.match(await revisionRows.first().innerText(),/USB RGB-D/);
      assert.match(await revisionRows.last().innerText(),/Odkurzacz H40/);
      await revisions.getByLabel("Sortowanie").selectOption("oldest");
      assert.match(await revisionRows.first().innerText(),/Odkurzacz H40/);
      await revisions.getByLabel("Sortowanie").selectOption("newest");

      await roomHeader.getByLabel("Budynek",{exact:true}).selectOption("building-1");
      await roomHeader.getByLabel("Kondygnacja",{exact:true}).selectOption("level-1");
      await roomHeader.getByLabel("Pomieszczenie",{exact:true}).selectOption("salon");
      await page.getByText("profile-salon-current / 2",{exact:true}).waitFor();
      await roomHeader.getByText("Pozycje robotów na mapie niepotwierdzone",{exact:true}).waitFor();
      const currentProfiles = page.locator("article").filter({hasText:"Bieżąca kalibracja kamer"});
      assert.equal(await currentProfiles.count(),2);
      assert.equal(await currentProfiles.getByText("profile-other-template / 1",{exact:true}).count(),1);
      const oldProfile = page.getByText("profile-salon-history / 1",{exact:true});
      const unverifiedProfile = page.getByText("profile-unverified / 3",{exact:true});
      assert.equal(await oldProfile.isVisible(),false);
      assert.equal(await unverifiedProfile.isVisible(),false);
      await page.getByText("Historia i pozostałe profile kalibracji (2)",{exact:true}).click();
      await oldProfile.waitFor();
      await unverifiedProfile.waitFor();
      await openRevision("Odkurzacz H40");
      const sourceView=page.locator("[data-map-mode=source]:visible");
      const paintedLayer = async layerId => {
        await page.waitForFunction(layerId => {
          const canvas = Array.from(document.querySelectorAll("[data-map-mode=source] canvas[data-map-kind]"))
            .find(item => item.offsetWidth && item.getAttribute("aria-label")?.endsWith(" " + layerId));
          return !!canvas?.getContext("2d").getImageData(0,0,canvas.width,canvas.height)
            .data.some((value, i) => i % 4 === 3 && value > 0);
        },layerId);
      };
      await paintedLayer("vacuum-grid");
      await sourceView.getByLabel("Obszar skanu").selectOption({label:"Strefa dzienna"});
      bindingConflict=true;
      await sourceView.getByRole("button",{name:"Przypisz do pokoju",exact:true}).click();
      await sourceView.getByText("Przypisania zmieniły się.",{exact:false}).waitFor();
      await sourceView.getByRole("button",{name:"Ponów",exact:true}).click();
      await sourceView.getByRole("button",{name:"Przypisz do pokoju",exact:true}).click();
      await sourceView.getByText("Strefa dzienna · Budynek 1 / Poziom 1 / Salon główny").waitFor();
      assert.deepEqual(roomBindings.bindings[0],{map:mapRef(mapRecords[0]),
        room:{building_id:"building-1",level_id:"level-1",room_id:"salon"},zone_layer_id:"vacuum-grid",zone_id:"z1"});
      await sourceView.getByText("Wstępnie zaakceptowana",{exact:true}).waitFor();
      const savedBindings=roomBindings.bindings;
      roomBindings={revision:roomBindings.revision+1,bindings:[]};
      const refreshRoom=roomHeader.getByRole("button",{name:"Odśwież modele",exact:true});
      await refreshRoom.click();
      await sourceView.getByText("Brak przypisania do pokoju").waitFor();
      assert.equal(await sourceView.getByText("Wstępnie zaakceptowana",{exact:true}).count(),0);
      roomBindings={revision:roomBindings.revision+1,bindings:savedBindings};
      await refreshRoom.click();
      await sourceView.getByText("Wstępnie zaakceptowana",{exact:true}).waitFor();
      await sourceView.getByText("Strefa dzienna · Budynek 1 / Poziom 1 / Salon główny").waitFor();
      await page.evaluate(()=>{
        const url=new URL(location.href);
        url.searchParams.delete("map"); url.searchParams.delete("revision");
        history.pushState(null,"",url); window.dispatchEvent(new Event("vision-route"));
      });
      await sourceView.getByRole("button",{name:"Kody surowe",exact:true}).click();
      await sourceView.getByText("255 · vendor-code",{exact:true}).waitFor();
      const originalSourceCanvas=await sourceView.locator("canvas[data-map-kind=grid]").elementHandle();
      const delayedContext=holdRead();
      roomContextGate=delayedContext;
      try {
        await refreshRoom.click();
        await delayedContext.started;
        await refreshRoom.waitFor({state:"visible"});
        assert(await refreshRoom.isDisabled(),"room context request is pending");
        assert(await originalSourceCanvas.evaluate(element=>element.isConnected),"default source viewport survives context reload");
        assert(await sourceView.getByText("255 · vendor-code",{exact:true}).isVisible(),"source display mode survives context reload");
      } finally { delayedContext.finish(); }
      await roomHeader.locator("[data-room-status]").waitFor();
      assert(await originalSourceCanvas.evaluate(element=>element.isConnected),"default source viewport survives returned context");
      await originalSourceCanvas.dispose();
      await sourceView.getByRole("button",{name:"Mapa zajętości",exact:true}).click();
      await catalog();
      await page.getByLabel("Tylko skany przypisane do pokoju").check();
      assert.equal(await page.locator("article").filter({hasText:"Meta Quest 3"}).filter({visible:true}).count(),0);
      await page.getByLabel("Tylko skany przypisane do pokoju").uncheck();
      await openRevision("Odkurzacz H40");
      await sourceView.getByRole("button",{name:"Usuń przypisanie",exact:true}).click();
      await sourceView.getByText("Brak przypisania do pokoju").waitFor();
      assert.equal(roomBindings.bindings.length,0);
      await sourceView.getByText("Brak kompletnego przeliczenia indeksów",{exact:false}).waitFor();
      assert.equal(await sourceView.locator("[data-map-bounds]").textContent(),"kolumna [0 … 2] · wiersz [0 … 2]");
      await openRevision("Meta Quest 3");
      await sourceView.getByLabel("Warstwa",{exact:true}).selectOption("surface");
      await paintedLayer("surface");
      await sourceView.getByText("Materiał testowy").waitFor();
      await sourceView.getByLabel("Rzut 2D").selectOption({label:"right / back"});
      assert.equal(await sourceView.locator("[data-map-bounds]").textContent(),"right [-1 … 1] · back [-2 … 2]");
      for (const layerId of ["mesh","cloud","samples","registered-grid"]) {
        await sourceView.getByLabel("Warstwa",{exact:true}).selectOption(layerId);
        await paintedLayer(layerId);
      }
      await sourceView.getByRole("button",{name:"Widok 3D",exact:true}).click();
      const orbit=sourceView.locator("canvas[data-map-orbit]");
      await orbit.waitFor();
      assert.equal(await orbit.getAttribute("data-map-up"),"up");
      await page.waitForFunction(() => {
        const canvas=document.querySelector("[data-map-mode=source] canvas[data-map-orbit]");
        return canvas?.getContext("2d").getImageData(0,0,canvas.width,canvas.height).data.some((value,i)=>i%4===1&&value>150);
      });
      const initialOrbit=await orbit.evaluate(canvas=>canvas.toDataURL());
      await sourceView.getByRole("button",{name:"Obrót w prawo",exact:true}).click();
      await page.waitForFunction(before => document.querySelector("[data-map-mode=source] canvas[data-map-orbit]").toDataURL()!==before,initialOrbit);
      await sourceView.getByRole("button",{name:"Dopasuj widok",exact:true}).click();
      await sourceView.getByLabel("floor · polygon").uncheck();
      await sourceView.getByRole("button",{name:"Widok 2D",exact:true}).click();
      await sourceView.getByLabel("Warstwa",{exact:true}).selectOption("precision-grid");
      await paintedLayer("precision-grid");
      failMapDetail=true;
      await openRevision("Odkurzacz H40");
      await page.getByText("Nie udało się odczytać mapy.",{exact:false}).waitFor();
      failMapDetail=false;
      invalidMapDetail=true;
      await click("Ponów");
      await page.getByText("Nie udało się odczytać mapy.",{exact:false}).waitFor();
      invalidMapDetail=false;
      await click("Ponów");
      await sourceView.locator("canvas[data-map-kind=grid]").waitFor();
      mapMode="failed";
      await page.evaluate(()=>window.changeTransport());
      await page.getByText("Nie udało się odczytać mapy.",{exact:false}).waitFor();
      assert.equal(await sourceView.locator("canvas").count(),0,"transport change must not retain old maps");
      mapMode="ready";
      await click("Ponów");
      await sourceView.locator("canvas[data-map-kind=grid]").waitFor();
      await page.setViewportSize({width:375,height:800});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"mobile map overflow");
      await sourceView.getByRole("button",{name:"Kody surowe",exact:true}).click();
      await sourceView.getByText("255 · vendor-code",{exact:true}).waitFor();
      await sourceView.getByRole("button",{name:"Mapa zajętości",exact:true}).click();
      assert.equal(occupancyRequests.length,0,"no fusion requests for source-local map");
      sharedRoom=true;
      await roomHeader.getByRole("button",{name:"Odśwież modele",exact:true}).click();
      await sourceView.getByLabel("Wybierz model lub rewizję",{exact:true}).selectOption("shared");
      await page.locator("[data-shared-occupancy]:visible").waitFor();
      assert.equal(occupancyRequests.length,1,"shared occupancy fetched once for context revision");
      const occupancyCanvas=page.locator("[data-shared-occupancy]:visible");
      await occupancyCanvas.focus();
      await occupancyCanvas.press("ArrowRight");
      await occupancyCanvas.press("ArrowUp");
      await page.locator("[data-cell-evidence]").getByText("Konflikt · Pochodzenie warstw").waitFor();
      await page.locator("[data-cell-evidence]").getByText(/vacuum \/ r1/).waitFor();
      await page.getByText("Obiekty pomieszczenia · 1",{exact:true}).click();
      await page.getByRole("link",{name:"Laptop służbowy",exact:true}).waitFor();
      await sourceTab("Kreator skanowania");
      await page.getByText("Brak aktywnych skanów w tym pomieszczeniu.").waitFor();
      await page.getByLabel("Nazwa skanu").fill("Test scan");
      await page.getByLabel("H40 · mapa odkurzacza").check();
      await page.getByLabel("Quest · geometria pomieszczenia").check();
      await page.getByLabel("USB RGB-D · rekonstrukcja głębi").check();
      await click("Rozpocznij skan");
      const session = page.locator("[data-scan-session=open]");
      await session.waitFor();
      assert(await page.getByRole("button", { name: "Zakończ i zapisz mapy" }).isDisabled());
      const h40 = page.locator("[data-scan-source=h40]");
      const quest = page.locator("[data-scan-source=quest]");
      const usb = page.locator("[data-scan-source=usb]");
      assert(await h40.getByRole("button", { name: "Przechwyć automatycznie" }).isDisabled());
      await h40.getByRole("button", { name: "Pobierz listę odkurzaczy" }).click();
      await h40.getByLabel("Odkurzacz").waitFor();
      assert.deepEqual(await h40.getByLabel("Odkurzacz").locator("option").allTextContents(), ["H40"]);
      await h40.getByRole("button", { name: "Pobierz mapę H40 ze Smart Life" }).click();
      await page.getByText("Nie udało się pobrać mapy H40 ze Smart Life.", { exact: false }).waitFor();
      await h40.getByRole("button", { name: "Pobierz mapę H40 ze Smart Life" }).click();
      await h40.locator("[data-scan-stage=ready]").waitFor();
      await quest.locator("input[type=file]").setInputFiles({
        name: "quest.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(mapRecords[1].document)),
      });
      await quest.getByRole("button", { name: "Prześlij dane" }).click();
      await quest.locator("[data-scan-stage=failed]").waitFor();
      await quest.getByRole("button", { name: "Prześlij dane" }).click();
      await quest.locator("[data-scan-stage=ready]").waitFor();
      await usb.locator("input[type=file]").setInputFiles({
        name: "reconstruction.jsonl", mimeType: "application/x-ndjson", buffer: Buffer.from('{"sample":1}\n{"sample":2}\n'),
      });
      await usb.getByRole("button", { name: "Prześlij dane" }).click();
      await usb.locator("[data-scan-stage=ready]").waitFor();
      await usb.getByText("Szczegóły techniczne", { exact: true }).click();
      await usb.getByText("Próbki 2", { exact: true }).waitFor();
      await usb.getByText("Punkty 5", { exact: true }).waitFor();
      await usb.getByText("Pokrycie przestrzeni nieznane").waitFor();
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile wizard overflow");
      await click("Zakończ i zapisz mapy");
      await page.locator("[data-scan-session=finalizing]").waitFor();
      await click("Dokończ zapis map");
      await page.locator("[data-scan-session=finished]").waitFor();
      await h40.getByRole("button", { name: "Pokaż zapisaną mapę" }).click();
      await page.locator("canvas[data-map-kind=grid]").waitFor();
      await sourceTab("Kreator skanowania");
      await page.getByLabel("Nazwa skanu").fill("Cancel me");
      await page.getByLabel("Quest · geometria pomieszczenia").check();
      await click("Rozpocznij skan");
      await page.locator("[data-scan-session=open]").waitFor();
      await click("Anuluj skan");
      await click("Potwierdź anulowanie skanu");
      await page.locator("[data-scan-session=cancelled]").waitFor();
      await page.getByLabel("Nazwa skanu").fill("Revision conflict");
      await page.getByLabel("Quest · geometria pomieszczenia").check();
      await click("Rozpocznij skan");
      await page.locator("[data-scan-session=open]").waitFor();
      await quest.locator("input[type=file]").setInputFiles({
        name: "quest.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(mapRecords[1].document)),
      });
      await quest.getByRole("button", { name: "Prześlij dane" }).click();
      await quest.locator("[data-scan-stage=ready]").waitFor();
      await click("Zakończ i zapisz mapy");
      await page.locator("[data-scan-session=finalizing]").waitFor();
      await page.getByText("Konflikt rewizji blokuje zapis.", { exact: false }).waitFor();
      assert.equal(await page.getByRole("button", { name: "Dokończ zapis map" }).count(), 0);
      await click("Anuluj skan");
      await click("Potwierdź anulowanie skanu");
      await page.locator("[data-scan-session=cancelled]").waitFor();
      await click("Nowy kompleksowy skan Quest 3");
      await page.getByLabel("Nazwa skanu").fill("Kompleksowy test");
      assert(await page.getByLabel("Quest · geometria pomieszczenia").isChecked());
      assert(await page.getByLabel("Quest · geometria pomieszczenia").isDisabled());
      await click("Rozpocznij skan");
      await page.locator("[data-scan-bundle=waiting]").waitFor();
      assert.equal(await quest.locator("input[type=file]").count(), 0, "legacy map upload cannot finish a comprehensive scan");
      assert(await page.getByRole("button", {name:"Zakończ i zapisz mapy"}).isDisabled());
      const complex = [...scanSessions.values()].find(session => session.label === "Kompleksowy test");
      const artifact = {artifact_id:"artifact-1", modality:"scene", media_type:"application/json",
        size_bytes:100, received_bytes:50, verified:false};
      complex.sources[0].bundle = {capture_id:"capture-test", attempt_id:"attempt-test", status:"uploading",
        manifest_sha256:"d".repeat(64), artifacts:[artifact], map:null};
      complex.updated_ms++;
      await click("Odśwież skany");
      await page.locator("[data-scan-bundle=uploading]").waitFor();
      assert(await page.getByRole("button",{name:"Zakończ i zapisz mapy"}).isDisabled());
      assert.equal(await page.locator("progress").getAttribute("value"), "50");
      Object.assign(artifact,{received_bytes:100,verified:true});
      Object.assign(complex.sources[0].bundle,{status:"committed",map:mapRef(mapRecords[1])});
      Object.assign(complex.sources[0],{status:"ready",map:mapRef(mapRecords[1])});
      complex.updated_ms++;
      await click("Odśwież skany");
      await page.locator("[data-scan-bundle=committed]").waitFor();
      await page.locator("[data-scan-modality=depth]").getByText("Brak w archiwum").waitFor();
      await click("Rekonstrukcja offline · Dane źródłowe skanu");
      await page.locator("[data-scan-reconstruction=not_built]").waitFor();
      const requestsBeforeCaptureCatalogue = scanRequests.length;
      await click("Dane pomiarowe");
      const captureCatalogue = page.locator("[data-scan-catalogue]");
      await captureCatalogue.locator(`[data-scan-attempt-row="${complex.session_id}"]`).getByRole("button", {name: "Dane z pomiaru"}).click();
      const captureDetails = captureCatalogue.locator(`[data-catalogue-capture="${complex.session_id}"]`);
      await captureDetails.getByLabel("Dane źródłowe skanu").waitFor();
      assert.equal(await captureDetails.getByLabel("Dane źródłowe skanu").inputValue(), "scene");
      await captureDetails.getByRole("button", {name:"Pokaż geometrię 2D/3D"}).click();
      await captureDetails.getByRole("button", {name:"Widok 3D",exact:true}).waitFor();
      assert(scanRequests.slice(requestsBeforeCaptureCatalogue).every(([method]) => method === "GET"));
      await captureDetails.getByRole("button", {name:"Otwórz sesję"}).click();
      await click("Rekonstrukcja offline · Dane źródłowe skanu");
      await page.locator("[data-scan-reconstruction=not_built]").waitFor();
      await click("Przelicz model");
      await page.locator("[data-scan-reconstruction=pending]").waitFor();
      await page.getByText("Wynik dostępny, oczekuje na kwalifikację.").waitFor();
      await click("Zakończ i zapisz mapy");
      await page.locator("[data-scan-session=finished]").waitFor();
      scanSessions.set("usb-observation", {
        schema_version: 1, session_id: "usb-observation", label: "USB observations", status: "open", created_ms: 1, updated_ms: 1,
        sources: [{ source: "usb", status: "waiting", error: null, map: null, input_map: null,
          layer_count: null, sample_count: null, point_count: null, input_kind: "evidence", contribution: "observation", capture_available: false },
        { source: "h40", status: "waiting", error: null, map: null, input_map: null,
          layer_count: null, sample_count: null, point_count: null, input_kind: "evidence", contribution: "observation", capture_available: false }],
      });
      await click("Odśwież skany");
      await page.getByLabel("Tylko skany przypisane do pokoju").uncheck();
      await page.getByLabel("Wybierz skan").selectOption("usb-observation");
      await usb.getByText("Tryb obserwacji RGB/IR zapisuje dowody bez wymagania mapy głębi.").waitFor();
      assert.equal(await usb.locator("input[type=file]").count(), 0);
      assert.equal(await usb.getByRole("button", { name: "Prześlij dane" }).count(), 0);
      await h40.locator("[data-scan-stage=waiting]").waitFor();
      assert.equal(await h40.getByRole("button", { name: "Pobierz listę odkurzaczy" }).count(), 0);
      assert.equal(await h40.locator("input[type=file]").count(), 0);
      await sourceTab("Dopasowanie map");
      const qualification = page.locator("[data-environment-qualification]");
      await qualification.getByText("Kwalifikacja fizyczna · niezweryfikowana", {exact:false}).waitFor();
      const checkReadiness = qualification.getByRole("button", {name:"Sprawdź gotowość Questa"});
      const captureNative = qualification.getByRole("button", {name:"Zamroź próbkę natywnej głębi"});
      const captureRegistered = qualification.getByRole("button", {name:"Zamroź próbkę RGB–głębia"});
      await checkReadiness.click();
      await qualification.getByText("Brak zweryfikowanego wspólnego zegara", {exact:true}).waitFor();
      assert.equal(await captureNative.count(), 0);
      assert.equal(await captureRegistered.count(), 0);
      async function fillPhysicalMeasurement() {
        const submit = qualification.getByRole("button", {name:"Porównaj z pomiarem fizycznym"});
        await submit.waitFor();
        assert.equal(await submit.isEnabled(), false);
        for (const [label, value] of Object.entries({"Identyfikator kalibracji":"external-cal","Szerokość kalibracji (px)":"320",
          "Wysokość kalibracji (px)":"180",fx:"250",fy:"250",cx:"160",cy:"90","Odległość Z zmierzona przyrządem (m)":"1.75",
          Lewa:"10",Góra:"20",Prawa:"60",Dół:"55"})) {
          await qualification.getByLabel(label, {exact:true}).fill(value);
        }
        await submit.click();
        const measured = qualification.locator("[data-environment-measurement]");
        await measured.getByText("Pokrycie obszaru · 90%", {exact:true}).waitFor();
        await measured.getByText("Średni błąd bezwzględny · 0.024 m", {exact:true}).waitFor();
        await measured.getByText("Kwalifikacja fizyczna · niezweryfikowana", {exact:true}).waitFor();
      }
      environmentMode = "native";
      await checkReadiness.click();
      await captureNative.waitFor();
      assert.equal(await captureRegistered.count(), 0);
      await captureNative.click();
      await qualification.getByRole("img", {name:"Wizualizacja zamrożonej natywnej głębi"}).waitFor();
      await fillPhysicalMeasurement();
      assert.equal(await qualification.getByLabel("Plik ProjectionRequest (.json)").count(), 0);
      environmentMode = "registered";
      await checkReadiness.click();
      await captureRegistered.click();
      await qualification.getByRole("img", {name:"Zamrożona klatka RGB"}).waitFor();
      await fillPhysicalMeasurement();
      await qualification.getByLabel("Plik ProjectionRequest (.json)").setInputFiles({
        name:"projection.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(projectionRequest)),
      });
      await qualification.getByRole("button", {name:"Oblicz położenie obserwacji"}).click();
      await qualification.locator("[data-environment-projection=unknown]").waitFor();
      await qualification.getByText("Położenie nieznane", {exact:false}).waitFor();
      await page.getByLabel("Plik żądania RegistrationRequest (.json)").setInputFiles({
        name: "registration.json", mimeType: "application/json", buffer: Buffer.from('{"version":1}'),
      });
      await click("Oblicz dopasowanie");
      await page.locator("[data-registration-status=pending]").waitFor();
      await page.getByText("metric_basis_unverified", { exact: false }).waitFor();
      const download = page.getByRole("link", { name: "Pobierz wynik JSON" });
      await download.waitFor();
      const resultDownload = await Promise.all([page.waitForEvent("download"), download.click()]);
      assert.equal(resultDownload[0].suggestedFilename(), "registration-" + "f".repeat(64) + ".json");
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile registration overflow");
      await require("./shared-space.cjs")(page, base);
      await require("./world-context.cjs")(page, base, [...mapSummaries]);
      await openRevision("Odkurzacz H40");
      await page.locator("canvas[data-map-kind=grid]:visible").waitFor();
      await sourceTab("Kreator skanowania");
      await roomHeader.getByLabel("Budynek").selectOption("building-1");
      await roomHeader.getByLabel("Kondygnacja").selectOption("level-1");
      await roomHeader.getByLabel("Pomieszczenie", {exact: true}).selectOption("salon");
      await page.getByLabel("Nazwa skanu").fill("Direct scan");
      await page.getByLabel("Quest · geometria pomieszczenia").check();
      await page.getByLabel("USB RGB-D · rekonstrukcja głębi").check();
      await page.getByLabel("Rodzaj wkładu USB").selectOption("observation");
      await click("Rozpocznij skan");
      await quest.locator("[data-capture-status=waiting]").waitFor();
      assert.equal(await usb.locator("input[type=file]").count(), 0);
      assert.match(await quest.getByRole("link", {name: "Otwórz skaner XR"}).getAttribute("href"), /^\/xr\?session=[^&]+$/);
      assert.equal(await quest.getByLabel("Token skanera").isVisible(), false);
      await quest.getByText("AAAAAAAA", {exact: true}).waitFor();
      await quest.getByRole("button", {name: "Połącz ze skanem"}).click();
      await quest.getByText("Połączono. Mapa pojawi się po zakończeniu skanu.").waitFor();
      await quest.getByText("Połączenie awaryjne", {exact: true}).click();
      await quest.getByRole("button", {name: "Wygeneruj token sesji"}).click();
      await quest.getByLabel("Token skanera").waitFor();
      assert.equal(await quest.getByLabel("Token skanera").inputValue(), "test-pairing-token");
      const direct = [...scanSessions.values()].find(session => session.label === "Direct scan");
      Object.assign(direct.sources.find(source => source.source === "quest"), {
        status: "ready", map: mapRef(mapRecords[1]), capture_status: "ready",
        progress: {seq: 3, status: "ready", accepted_count: 7, rejected_count: 1, frame_id: metricFrame.id,
          pose: {tracking: "tracked", kind: "headset", position_m: [0, 1, 0], orientation: [0, 0, 0, 1]}},
        transfer: {received_bytes: 4096, next_seq: 2},
      });
      direct.updated_ms += 1;
      await quest.getByText("Szczegóły techniczne", {exact: true}).click();
      await quest.getByText("Przyjęte 7", {exact: true}).waitFor();
      await quest.getByRole("button", {name: "Podgląd pomiaru"}).click();
      await page.locator("canvas[data-map-kind=polygon]:visible").waitFor();
      await page.getByRole("button", {name: "Widok 3D"}).filter({visible:true}).click();
      await page.locator("[data-map-pose]").waitFor();
      await sourceTab("Dopasowanie map");
      await page.getByText("Edytor punktów FIT/CHECK", {exact: true}).click();
      await page.getByLabel("Mapa źródłowa").selectOption({label: "vacuum / r1 · cell"});
      await page.getByLabel("Mapa docelowa").selectOption({label: "room / r2 · m"});
      const controlRows = page.getByRole("group", {name: "FIT", exact: true}).locator("input[type=number]")
        .or(page.getByRole("group", {name: "CHECK", exact: true}).locator("input[type=number]"));
      assert.equal(await controlRows.count(), 28);
      for (let index = 0; index < 28; index++) {
        const point = Math.floor(index / 4);
        const coordinate = index % 4;
        await controlRows.nth(index).fill(String(coordinate % 2 === 0 ? point : point ** 2));
      }
      const editorSubmit = page.getByRole("button", {name: "Oblicz dopasowanie"}).first();
      assert(await editorSubmit.isEnabled());
      await editorSubmit.click();
      await page.locator("[data-registration-status=pending]").waitFor();
      await openRevision("Odkurzacz H40");
      await page.locator("canvas[data-map-kind=grid]:visible").waitFor();

      await page.getByRole("button", { name: "Na żywo", exact: true }).click();
      console.log("Scan wizard OK: on-demand sessions, H40 read/retry, Quest upload/retry, USB JSONL counts, recover finish, cancel, open saved map, registration and mobile");
      assert.equal(await page.locator("[data-live] img").count(), 7);
      assert(mapRequests.every(path => !path.endsWith("/active")));
      console.log("Spatial maps OK: read-only catalogue, five layer kinds, native axes and indices, detail retry, mobile, unchanged camera wall");
      await page.setViewportSize({ width: 375, height: 800 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        "mobile wall overflow",
      );
      await page.setViewportSize({ width: 1440, height: 960 });
      disconnectQuest = true;
      await page.locator("[data-live=quest]").waitFor({ state: "detached" });
      assert.equal(await page.locator("[data-live]").count(), 6);
      await page.getByLabel("Tylko dostępne").check();
      assert.equal(await page.locator("[data-slot]").count(), 6);
      freezeDepth = true;
      await page
        .locator("[data-live=rgbd]")
        .waitFor({ state: "detached", timeout: 5000 });
      await page.waitForResponse(
        (response) =>
          response.request().headers()["x-vision-view"] === "b".repeat(32),
      );
      await page.evaluate(
        () =>
          new Promise((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
          ),
      );
      assert.equal(await page.locator("[data-live]").count(), 5);
      freezeDepth = false;
      await page.locator("[data-live=rgbd] img").waitFor();
      await click("Rozłącz");
      await click("Rozłącz");
      assert.equal(await page.locator("[data-live]").count(), 5);
      await page.evaluate(() => clearInterval(window.publisher));
      await page
        .locator("[data-live]")
        .first()
        .waitFor({ state: "detached", timeout: 5000 });
      passivePreviews = true;
      questProviderState = { version: 1, source_id: "quest", available: true, enabled: true, streaming: true,
        frame_age_seconds: 0.1, reason: "live", session_id: "passive-quest", profile: "stereo_640", profile_control: true };
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      const allowedSensors = { rgb: true, depth: false, pose: true };
      questProviderState.control = { available: true, state: "active", desired: allowedSensors, actual: allowedSensors,
        revision: 10, applied_revision: 10, reason: "active", capabilities: allowedSensors, can_control: true, streaming: true };
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      await page.locator("[data-camera-column=operator-quest] [data-live=quest]").waitFor();
      const stopMeasurements = page.getByRole("button", { name: "Wyłącz pomiary", exact: true });
      await stopMeasurements.waitFor();
      const controlResponse = page.waitForResponse(response => response.url().endsWith("/quest/control"));
      await stopMeasurements.click();
      assert.equal((await controlResponse).status(), 200);
      const offSensors = { rgb: false, depth: false, pose: false };
      questProviderState.control = { ...questProviderState.control, revision: 11, applied_revision: 11, actual: offSensors, desired: offSensors, state: "idle", streaming: false };
      questProviderState.enabled = false;
      questProviderState.streaming = false;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      await page.getByRole("button", { name: "Włącz pomiary", exact: true }).waitFor();
      assert.equal(await page.locator("[data-live=quest]").count(), 0, "inactive Quest retains its controls without a preview");
      delete questProviderState.control;
      questProviderState.enabled = true;
      questProviderState.streaming = true;
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      await page.locator("[data-camera-column=operator-quest] [data-live=quest]").waitFor();
      await page.locator("[data-live=quest] [data-camera-settings]").click();
      const captureProfile = page.locator("[data-camera-details=quest]").getByLabel("Profil przechwytywania");
      assert.equal(await captureProfile.inputValue(), "stereo_640");
      const requestedProfile = page.waitForResponse(response => response.url().endsWith("/quest/profile"));
      await captureProfile.selectOption("stereo_1280");
      assert.equal((await requestedProfile).status(), 200);
      await page.getByText("Trwa zmiana profilu na goglach…").waitFor();
      let releasePreview;
      passivePreviewGate = new Promise(resolve => { releasePreview = resolve; });
      await page.waitForRequest(request => request.url() === base + "/api/vision/v1/camera-previews");
      questProviderState = {...questProviderState, enabled: false, streaming: false, frame_age_seconds: null, reason: "stopped"};
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      await page.locator("[data-camera-column=operator-quest]").getByText("Dostępna · wyłączona").waitFor();
      const oldResponse = page.waitForResponse(response => response.url() === base + "/api/vision/v1/camera-previews");
      releasePreview();
      passivePreviewGate = null;
      await oldResponse;
      passivePreviews = false;
      await page.waitForTimeout(600);
      assert.equal(await page.locator("[data-live=quest]").count(), 0, "late cached Quest response cannot revive a stopped stream");
      questEnvironment = true;
      passivePreviews = true;
      questProviderState = {...questProviderState, enabled: true, streaming: false, frame_age_seconds: 0.1, reason: "depth_only", profile: "environment", profile_control: false};
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      const envCard = page.locator("[data-camera-column=operator-quest]");
      await envCard.locator("[data-environment-depth-legend]").waitFor();
      assert.equal(await envCard.locator("[data-live-layer]").inputValue(), "environment_depth");
      questEnvironment = false;
      passivePreviews = false;
      questProviderState = {...questProviderState, enabled: false, reason: "stopped", frame_age_seconds: null};
      await page.evaluate(state => window.emitProviderState("/api/vision/v1/quest/ws", state), questProviderState);
      await envCard.locator("[data-environment-depth-legend]").waitFor({state: "detached"});
      questProviderState = null;
      questProviderError = 403;
      passivePreviews = true;
      const denied = page.waitForResponse(response => response.url().endsWith("/quest/status") && response.status() === 403);
      await page.evaluate(() => window.failProviderSockets("/api/vision/v1/quest/ws"));
      await denied;
      assert.equal(await page.locator("[data-live=quest]").count(), 0, "authorization failure cannot enable a legacy preview");
      questProviderError = 404;
      await page.waitForResponse(response => response.url().endsWith("/quest/status") && response.status() === 404);
      await page.locator("[data-camera-column=operator-quest] [data-live=quest]").waitFor();
      passivePreviews = false;
      console.log(
        "Camera wall OK: 5 tabs + 2 codes, focus, mobile, isolation, expiry, frozen feed recovery, Quest STOP and legacy rollback",
      );
      wifiConfigured = true;
      sharedPreviewActive = true;
      robotsActive = true;
      robotControlsAvailable = true;
      await click("Odśwież kamery");
      await page.locator("[data-live=xiaomi]").waitFor();
      const riderCard = page.locator("[data-slot=rider]");
      const loonaCard = page.locator("[data-slot=loona]");
      await loonaCard.getByRole("checkbox", { name: /Rysowanie AI/ }).waitFor();
      await riderCard.getByRole("checkbox", { name: /Kamera/ }).waitFor();
      for (const card of [riderCard, loonaCard]) {
        const preview = await card.locator("[data-preview-viewport]").boundingBox();
        const settings = await card.locator("[data-camera-settings]").boundingBox();
        const cameras = await card.getByRole("checkbox", { name: /Kamera/ }).boundingBox();
        assert(cameras.y > preview.y + preview.height, "robot controls must follow the preview");
        assert(cameras.y > settings.y + settings.height, "robot controls must follow the standard actions");
      }
      const xiaomiPreview = await page.locator("[data-slot=xiaomi] [data-preview-viewport]").boundingBox();
      const riderPreview = await riderCard.locator("[data-preview-viewport]").boundingBox();
      assert(Math.abs(xiaomiPreview.y - riderPreview.y) < 0.6, "robot controls must not offset previews on the same row");
      console.log("Robot camera control layout OK: aligned previews and controls below standard actions");
      await page.evaluate(()=>{
        const url=new URL(location.href);
        url.searchParams.set("object","test-laptop");
        url.searchParams.set("view","objects");
        history.pushState(null,"",url);
        window.dispatchEvent(new Event("vision-route"));
        window.samePanelDocument = true;
      });
      const objectWorkspace=page.locator("[data-object-workspace]");
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      const historySummary=objectWorkspace.getByText("Historia obserwacji",{exact:true});
      await historySummary.click();
      await objectWorkspace.getByText("Miejsce ujęcia: Salon (b/l/salon)",{exact:false}).waitFor();
      await objectWorkspace.getByText("Powiązania przy potwierdzeniu · r7 (1)").click();
      await objectWorkspace.getByText("quest · r1 · aaaaaaaaaaaa · powiązanie historyczne").waitFor();
      await historySummary.click();
      const temporalMemory=objectWorkspace.locator("[data-object-memory]");
      await temporalMemory.getByText("Potwierdzono różne miejsca ujęcia. Sprawdź historię.").waitFor();
      await temporalMemory.getByText("Potwierdzone miejsca ujęć",{exact:true}).click();
      await temporalMemory.getByText("Salon (b/l/salon)",{exact:true}).waitFor();
      await temporalMemory.getByText("Sypialnia (b/l/bed)",{exact:true}).waitFor();
      await temporalMemory.getByText("Wybrane potwierdzenie dotyczy starszego ujęcia w tej samej sesji.").waitFor();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).click();
      await page.waitForURL(/view=live/);
      assert.equal(new URL(page.url()).searchParams.get("object"),"test-laptop");
      await page.locator("[data-object-memory]:visible").getByText("Miejsce ujęcia: Salon").waitFor();
      await page.getByRole("link",{name:"Zobacz na mapie",exact:true}).click();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      assert.equal(await page.evaluate(()=>window.samePanelDocument),true,"returning to object must stay in the same document");
      await page.goBack();
      await page.waitForURL(/view=live/);
      await page.locator("[data-object-memory]:visible").getByText("Miejsce ujęcia: Salon").waitFor();
      await page.goBack();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      assert.equal(await objectWorkspace.locator("[data-catalog-object=test-laptop]").getAttribute("aria-pressed"),"true");
      await page.getByRole("button",{name:"Na żywo",exact:true}).click();
      assert.equal(new URL(page.url()).searchParams.get("view"),"live");
      assert.equal(new URL(page.url()).searchParams.has("object"),false);
      await page.goBack();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      await page.goForward();
      await page.getByRole("button",{name:"Na żywo",exact:true}).waitFor();
      assert.equal(await page.getByRole("button",{name:"Na żywo",exact:true}).getAttribute("aria-pressed"),"true");
      await page.getByRole("button",{name:"Pomieszczenia",exact:true}).click();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      assert.equal(new URL(page.url()).searchParams.get("object"),"test-laptop");
      await objectWorkspace.getByRole("button",{name:"Dodaj obiekt"}).click();
      assert.equal(new URL(page.url()).searchParams.has("object"),false);
      await page.goBack();
      await objectWorkspace.getByRole("button",{name:"Pokaż źródło kamery"}).waitFor();
      assert.equal(new URL(page.url()).searchParams.get("object"),"test-laptop");
      console.log("Object and camera navigation OK: same object, unavailable source, link, Back/Forward, same document");
      for (const [building,level] of [["home",""],["building-1","level-1"]]) {
        await page.evaluate(({building,level})=>{
          const url=new URL(location.href);
          for(const [key,value] of Object.entries({view:"maps",section:"objects",map:"usb-room",revision:"r3",building,level})) {
            if(value)url.searchParams.set(key,value); else url.searchParams.delete(key);
          }
          url.searchParams.delete("room"); url.searchParams.delete("object"); url.searchParams.delete("model");
          history.pushState(null,"",url); window.dispatchEvent(new Event("vision-route"));
        },{building,level});
        await objectWorkspace.locator("canvas").waitFor();
        assert.equal(await objectWorkspace.getByLabel("Budynek",{exact:true}).inputValue(),building);
        assert.equal(await objectWorkspace.getByLabel("Kondygnacja",{exact:true}).inputValue(),level);
        assert.equal(await objectWorkspace.getByLabel("Pomieszczenie",{exact:true}).inputValue(),"", "incomplete workspace location must not inherit room from map metadata");
      }

    }
    if (origin) {
      const code = "f".repeat(32);
      const response = await page.request.post(origin + "/api/vision/v1/live", {
        headers: { "X-Vision-View": code },
        data: {
          source_id: "usb",
          session_id: "paired",
          sequence: 1,
          captured_ms: 1,
          profile: "hog",
          rgb: img.split(",")[1],
        },
      });
      assert.equal(response.status(), 200);
      await page.locator("input[name=code]").fill(code);
      await click("Połącz");
      await page.locator("[data-live=usb] img").waitFor();
      await page.locator("[data-live=usb]").waitFor({ state: "detached" });
      await click("Rozłącz");
      console.log("Paired view and expiry OK");
    }
    await click("Symulacja i pliki");
    await page.locator("article li strong").first().waitFor();
    await click("Pauza");
    await layer("depth");
    await layer("ir");
    await layer("segmentation");
    await layer("rgb");
    const count = requests.length;
    await click("Następna klatka");
    await page.waitForTimeout(500);
    assert.equal(requests.length, count + 1);
    assert.equal(requests.at(-1).sequence, requests[count - 1].sequence + 1);
    await page.getByRole("checkbox").check();
    await source("quest");
    await layer("right");
    assert.equal(await page.locator("article").count(), 2);
    assert.equal(
      await page
        .locator("[data-camera=quest] button[aria-label=Ramki]")
        .isDisabled(),
      true,
    );
    if (origin) {
      await page.locator("[data-camera=rgbd] button[data-layer=depth]").click();
      await page.locator("[data-camera=quest] button[data-layer=rgb]").click();
      await page
        .locator("section[lang]")
        .first()
        .screenshot({ path: join(root, "test-results", "panel.png") });
    }
    for (const width of [1440, 375]) {
      await page.setViewportSize({ width, height: 900 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        "horizontal overflow " + width,
      );
    }
    await page.getByRole("checkbox").uncheck();
    await source("xiaomi");
    await page.locator("[data-camera=xiaomi] img").waitFor();
    await page.locator('input[type=file][accept^="image/jpeg"]').setInputFiles({
      name: "test.png",
      mimeType: "image/png",
      buffer: Buffer.from(img.split(",")[1], "base64"),
    });
    await page.getByText("Koniec nagrania").waitFor();
    const upload = requests.at(-1);
    assert.equal(upload.source_id, "recording");
    assert(upload.rgb.startsWith("/9j/"));
    await click("Zamknij plik");
    await page.locator("[data-camera=recording] img").waitFor();
    if (origin) {
      const { mkdtempSync, rmSync } = require("node:fs");
      const directory = mkdtempSync(
        join(require("node:os").tmpdir(), "vision-clip-"),
      );
      const path = join(directory, "sample.webm");
      try {
        require("node:child_process").execFileSync("ffmpeg", [
          "-v",
          "error",
          "-f",
          "lavfi",
          "-i",
          "testsrc2=size=320x180:rate=5:duration=1",
          "-c:v",
          "libvpx",
          "-threads",
          "1",
          path,
        ]);
        await page.locator('input[type=file][accept^="image/jpeg"]').setInputFiles(path);
        await page.getByText("Koniec nagrania").waitFor();
        const samples = requests.filter(
          (r) => r.session_id === requests.at(-1).session_id,
        );
        assert.deepEqual(
          samples.map((r) => r.captured_ms),
          [0, 200, 400, 600, 800],
        );
        assert.equal(new Set(samples.map((r) => r.rgb)).size, 5);
        console.log("WebM playback OK", samples.length, "distinct frames");
        await click("Zamknij plik");
        await page.locator("[data-camera=recording] img").waitFor();
      } finally {
        rmSync(directory, { recursive: true, force: true });
      }
    }
    fail = true;
    await page.locator("select:not([data-profile]):visible").selectOption("hog");
    await page.getByRole("alert").waitFor();
    fail = false;
    await click("Ponów");
    await page.locator("article img").waitFor();
    assert.equal(requests.at(-1).profile, "hog");
    assert.deepEqual(errors, []);
    console.log(
      "Vision panel OK",
      origin ? "isolated API" : "mock",
      requests.length,
      "frames requested",
    );
  } finally {
    await browser.close();
  }
}
run().then(()=>origin?undefined:require("./object-catalog.cjs").run()).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
