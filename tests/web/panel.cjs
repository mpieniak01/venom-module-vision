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
      function camera({getFrame}) {
        window.cameraImage=getFrame();
        return ()=>{window.cameraStopped=true;};
      }
      createRoot(document.getElementById("app")).render(<VisionPanel request={request} startCamera={camera} uuid={()=>crypto.randomUUID()} language="pl"/>);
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
    let fail = false;
    let disconnectQuest = false;
    let freezeDepth = false;
    let sharedPreviewActive = false;
    const previewRequests = [];
    let seq = 0;
    await page.route("**/*", async (route) => {
      const req = route.request();
      if (!origin && req.url() === base + "/api/vision/v1/live-profile") {
        assert.equal(req.method(), "PUT");
        const { source, profile } = req.postDataJSON();
        if (profile === "inherit") delete status.live_profiles[source];
        else status.live_profiles[source] = profile;
        return route.fulfill({ json: status.live_profiles });
      }
      if (!origin && req.url() === base + "/api/v1/smart-home/camera-previews")
        return route.fulfill({
          json: [{ entity_id: "switch.camera", active: sharedPreviewActive }],
        });
      if (
        !origin &&
        req.url().startsWith(
          base + "/api/v1/smart-home/devices/switch.camera/camera-analysis/live",
        )
      ) {
        previewRequests.push(req.url());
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
    img = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 320;
      canvas.height = 180;
      canvas.getContext("2d").fillRect(0, 0, 320, 180);
      return canvas.toDataURL();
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
    assert.equal(await page.locator("[data-slot]").count(), 7);
    if (!origin) {
      assert.equal(await page.evaluate(() => !!window.cameraImage), false);
      for (const [source, profile] of [
        ["default", "raw"],
        ["xiaomi", "hog"],
        ["xiaomi", "inherit"],
        ["default", "provider"],
      ]) {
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
      sharedPreviewActive = true;
      await page.waitForTimeout(1100);
      await click("Odśwież status");
      await page.waitForFunction(
        () => window.cameraImage?.naturalWidth === 320,
      );
      await page.getByRole("heading", { name: "Aktywne podglądy · 1" }).waitFor();
      assert.equal(previewRequests.length, 1);
      assert(previewRequests[0].endsWith("?existing_only=true"));
      await click("Zatrzymaj Xiaomi w Vision");
      await page.waitForFunction(
        () => window.cameraStopped && !window.cameraImage.hasAttribute("src"),
      );
      await click("Otwórz podgląd Xiaomi");
      await page.waitForFunction(
        () => window.cameraImage?.naturalWidth === 320,
      );
      assert.equal(previewRequests.length, 2);
      assert(previewRequests[1].endsWith("/camera-analysis/live"));
      await click("Zatrzymaj Xiaomi w Vision");
      await page.waitForFunction(
        () => window.cameraStopped && !window.cameraImage.hasAttribute("src"),
      );
      status.recent_sources = ["quest", "xiaomi"];
      await click("Odśwież status");
      await page.getByText("Vision odbiera obraz").first().waitFor();
      await page.getByLabel("Tylko aktywne").check();
      assert.equal(await page.locator("[data-slot]").count(), 2);
      assert.equal(await page.locator("[data-live]").count(), 0);
      await page.getByLabel("Tylko aktywne").uncheck();
      status.recent_sources = [];
      await click("Odśwież status");
      await page
        .getByText("Vision odbiera obraz")
        .first()
        .waitFor({ state: "detached" });
    }
    assert.equal(
      await page.locator("[data-slot=recording], [data-slot] img").count(),
      0,
    );
    await page.locator("[data-slot=quest] summary").click();
    await page.locator("[data-slot=quest] details[open]").waitFor();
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
      await layer("right");
      await click("Wszystkie kamery");
      assert.equal(await page.locator("[data-live]").count(), 7);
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
