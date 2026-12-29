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
      ...(body.source_id === "quest" ? { right: img } : {}),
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
    diagnostics: { elapsed_ms: 2, inference_ms: 1, skew_ms: 0, device: "cpu" },
    depth_kind: "sensor",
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
        if (!result.ok) throw Error(String(result.status));
        return result.json();
      }
      function camera({source,getFrame,onResult}) {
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
    const errors = [],
      requests = [];
    page.on("pageerror", (error) => errors.push(error.message));
    const base = origin || "http://127.0.0.1:12345";
    let img;
    let img43;
    let fail = false;
    let disconnectQuest = false;
    let freezeDepth = false;
    let sharedPreviewActive = false;
    let wifiConfigured = true;
    let robotsActive = false;
    let failRiderSnapshot = false;
    const loonaId = "12345678-1234-1234-1234-123456789abc";
    const scans = [];
    const previewRequests = [];
    let seq = 0;
    let mapMode = "empty";
    let failMapDetail = false;
    let invalidMapDetail = false;
    const mapRequests = [];
    const nativeFrame = { id: "native-grid", unit: "cell", handedness: "unknown", axes: ["image_right", "image_down", "normal"] };
    const metricFrame = { id: "quest-local", unit: "m", handedness: "left", axes: ["right", "up", "forward"] };
    const localGrid = { kind: "grid", layer_id: "vacuum-grid", source_id: "h40", source_revision: "s1",
      frame_id: nativeFrame.id, status: "pending", width: 2, height: 2, origin: null, step: null, cells: [-1, 0, 1, -1] };
    const baseLayer = { source_id: "quest", source_revision: "s2", frame_id: metricFrame.id, status: "validated" };
    const mapRecords = [
      { sha256: "a".repeat(64), document: { schema_version: 1, map_id: "vacuum", revision: "r1",
        status: "pending", frame: nativeFrame, sources: [{ source_id: "h40", revision: "s1" }], layers: [localGrid] } },
      { sha256: "b".repeat(64), document: { schema_version: 1, map_id: "room", revision: "r2",
        status: "validated", frame: metricFrame, sources: [{ source_id: "quest", revision: "s2" }], layers: [
          { ...baseLayer, kind: "polygon", layer_id: "surface", semantic: "floor", vertices: [[-1, 0, -2], [1, 0, -2], [1, 0, 2], [-1, 0, 2]] },
          { ...baseLayer, kind: "mesh", layer_id: "mesh", vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles: [[0, 1, 2]] },
          { ...baseLayer, kind: "pointcloud", layer_id: "cloud", vertices: [[0, 0, 0], [1, 1, 1]] },
          { ...baseLayer, kind: "points", layer_id: "samples", vertices: [[0, 0, 0]] },
          { ...baseLayer, kind: "grid", layer_id: "registered-grid", width: 2, height: 2, origin: [-1, -2], step: 0.1, cells: [0, 1, -1, 0] },
          { ...baseLayer, kind: "grid", layer_id: "precision-grid", width: 2, height: 2, origin: [1e9, 1e9], step: 1e-12, cells: [0, 1, -1, 0] },
        ] } },
    ];
    const mapSummaries = mapRecords.map(({ sha256, document: { layers, schema_version, sources, ...doc } }) =>
      ({ ...doc, sha256, layer_count: layers.length }));
    await page.route("**/*", async (route) => {
      const req = route.request();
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
      if (!origin && req.url() === base + "/api/vision/v1/live-profile") {
        assert.equal(req.method(), "PUT");
        const { source, profile } = req.postDataJSON();
        if (profile === "inherit") delete status.live_profiles[source];
        else status.live_profiles[source] = profile;
        return route.fulfill({ json: status.live_profiles });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/camera-previews") {
        scans.push("xiaomi");
        return route.fulfill({
          json: wifiConfigured ? [{ entity_id: "switch.camera", active: sharedPreviewActive }] : [],
        });
      }
      if (!origin && req.url() === base + "/api/v1/rider/camera/pipeline") {
        scans.push("rider");
        return route.fulfill({ json: { supported: true, state: robotsActive ? "active" : "idle", camera_session: "test" } });
      }
      if (!origin && req.url() === base + "/api/loona/v1/status") {
        scans.push("loona");
        return route.fulfill({ json: { media: { id: loonaId, phase: robotsActive ? "connected" : "idle", frame_age_seconds: 0.1 } } });
      }
      if (!origin && [base + "/api/v1/rider/camera/vision-preview", base + `/api/loona/v1/media/${loonaId}/stream.mjpg`].includes(req.url())) {
        assert.equal(req.method(), "GET");
        const rider = req.url().endsWith("/vision-preview");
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
    await page.getByLabel("Tylko aktywne").uncheck();
    assert.equal(await page.locator("[data-slot]").count(), 7);
    await page.getByText("Ustawienia kamer i połączenia prywatne", { exact: true }).click();
    if (!origin) {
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
      scans.length = 0;
      sharedPreviewActive = true;
      robotsActive = true;
      await click("Odśwież kamery");
      await page.getByRole("heading", { name: "Aktywne podglądy · 3" }).waitFor();
      assert.deepEqual([...new Set(scans)].sort(), ["loona", "rider", "xiaomi"]);
      assert.equal(await page.locator("[data-live] img:visible").count(), 3);
      assert.equal(previewRequests.length, 1);
      assert(previewRequests[0].endsWith("?existing_only=true"));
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
      await page.setViewportSize({ width: 390, height: 960 });
      const [mobileXiaomi, mobileRider] = await Promise.all([viewport("xiaomi").boundingBox(), viewport("rider").boundingBox()]);
      near(mobileXiaomi.x, mobileRider.x, "mobile cameras stack vertically");
      assert(mobileRider.y > mobileXiaomi.y + mobileXiaomi.height);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
      await page.setViewportSize({ width: 1440, height: 960 });
      console.log("Camera viewport OK: equal dimensions, fixed positions, full frame, overlays, raw/processed/lost/recovered");
      console.log("Object browser OK: stable order, fixed height, pagination, frozen results and no nested scrollbars");
      sharedPreviewActive = false;
      const wifiRefresh = page.waitForResponse(response => response.url().endsWith("/camera-analysis/live"));
      await click("Odśwież kamery");
      await wifiRefresh;
      await page.getByRole("heading", { name: "Aktywne podglądy · 3" }).waitFor();
      assert(previewRequests.some(url => url.endsWith("/camera-analysis/live")));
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
      await page.getByLabel("Tylko aktywne").uncheck();
    }
    assert.equal(
      await page.locator("[data-slot=recording], [data-slot] img").count(),
      0,
    );
    await page.locator("[data-slot=quest] [data-camera-settings]").click();
    await page.locator("[data-camera-details=quest]").getByText("Możliwości", { exact: true }).waitFor();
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
      await page.locator("[data-live=quest]").getByText("Powiększ").click();
      assert.equal(await page.locator("[data-live]").count(), 1);
      await page.locator("[data-live=quest] select[data-live-layer]").selectOption("right");
      await click("Wszystkie kamery");
      assert.equal(await page.locator("[data-live]").count(), 7);
      const pairedRefresh = page.waitForResponse(response => response.request().headers()["x-vision-view"] === "a".repeat(32));
      await click("Odśwież kamery");
      await pairedRefresh;
      await page.getByRole("heading", { name: "Aktywne podglądy · 7" }).waitFor();
      assert.equal(mapRequests.length, 0, "maps are fetched only on demand");
      await page.getByText("Mapy przestrzeni", { exact: true }).click();
      await page.getByText("Brak zapisanych map.", { exact: true }).waitFor();
      assert.equal(await page.locator("[data-live] img").count(), 7);
      mapMode = "failed";
      await click("Odśwież mapy");
      await page.getByText("Nie udało się odczytać mapy.", { exact: false }).waitFor();
      mapMode = "ready";
      await click("Odśwież mapy");
      await page.locator("canvas[data-map-kind=grid]").waitFor();
      await page.getByText("Brak kompletnego przeliczenia indeksów", { exact: false }).waitFor();
      assert.equal(await page.locator("[data-map-bounds]").textContent(), "kolumna [0 … 2] · wiersz [0 … 2]");
      await page.getByText("oczekuje na kwalifikację", { exact: true }).first().waitFor();
      await page.getByLabel("Rewizja").selectOption({ label: "room / r2 · zweryfikowana" });
      await page.locator("canvas[data-map-kind=polygon]").waitFor();
      await page.getByLabel("Rzut 2D").selectOption({ label: "right / forward" });
      assert.equal(await page.locator("[data-map-bounds]").textContent(), "right [-1 … 1] · forward [-2 … 2]");
      await page.getByText("quest-local", { exact: true }).waitFor();
      await page.getByText("m", { exact: true }).first().waitFor();
      for (const [layerId, kind] of [["mesh", "mesh"], ["cloud", "pointcloud"], ["samples", "points"], ["registered-grid", "grid"]]) {
        await page.getByLabel("Warstwa", { exact: true }).selectOption(layerId);
        const canvas = page.locator("canvas[data-map-kind=" + kind + "]");
        await canvas.waitFor();
        await page.waitForFunction(kind =>
          document.querySelector("canvas[data-map-kind=" + kind + "]")
            .getContext("2d").getImageData(0, 0, 640, 400).data.some((value, i) => i % 4 === 3 && value > 0), kind);
      }
      assert.equal(await page.locator("[data-map-bounds]").textContent(), "right [-1 … -0.8] · up [-2 … -1.8]");
      await page.getByLabel("Warstwa", { exact: true }).selectOption("precision-grid");
      await page.waitForFunction(() =>
        document.querySelector("canvas[data-map-kind=grid]")
          .getContext("2d").getImageData(0, 0, 640, 400).data.some((value, i) => i % 4 === 3 && value > 0));
      failMapDetail = true;
      await page.getByLabel("Rewizja").selectOption({ label: "vacuum / r1 · oczekuje na kwalifikację" });
      await page.getByText("Nie udało się odczytać mapy.", { exact: false }).waitFor();
      assert.equal(await page.locator("canvas[data-map-kind]").count(), 0);
      failMapDetail = false;
      invalidMapDetail = true;
      await click("Ponów");
      await page.getByText("Nie udało się odczytać mapy.", { exact: false }).waitFor();
      assert.equal(await page.locator("canvas[data-map-kind]").count(), 0, "references must match map provenance");
      invalidMapDetail = false;
      await click("Ponów");
      await page.locator("canvas[data-map-kind=grid]").waitFor();
      assert.equal(await page.locator("[data-live] img").count(), 7);
      mapMode = "failed";
      await page.evaluate(() => window.changeTransport());
      await page.getByText("Nie udało się odczytać mapy.", { exact: false }).waitFor();
      assert.equal(await page.locator("canvas[data-map-kind]").count(), 0, "transport change must not retain old maps");
      assert.equal(await page.getByLabel("Rewizja").count(), 0);
      mapMode = "ready";
      await click("Odśwież mapy");
      await page.locator("canvas[data-map-kind=grid]").waitFor();
      await page.setViewportSize({ width: 375, height: 800 });
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile map overflow");
      await page.getByText("Mapy przestrzeni", { exact: true }).click();
      await page.locator("canvas[data-map-kind]").waitFor({ state: "detached" });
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
      await page.getByLabel("Tylko aktywne").check();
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
      console.log(
        "Camera wall OK: 5 tabs + 2 codes, focus, mobile, isolation, expiry, frozen feed recovery",
      );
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
    await page.locator("input[type=file]").setInputFiles({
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
        await page.locator("input[type=file]").setInputFiles(path);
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
    await page.locator("select:not([data-profile])").selectOption("hog");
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
run().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
