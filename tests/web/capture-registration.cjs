/* Exercise derived scan registration without mutating a real catalogue. */
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

const resultPath = "/api/vision/v1/reconstruction/captures/capture-1/results/result-1";
const sourceRef = { map_id:"derived", revision:"r1", sha256:"a".repeat(64) };
const targetRef = { map_id:"reference", revision:"r2", sha256:"b".repeat(64) };
const frame = { id:"capture-frame", axes:["right","down","forward"], unit:"m", handedness:"right" };
const room = { building:"home", level:"first", room:"salon" };
const source = { sha256:sourceRef.sha256, document:{ ...sourceRef, ...room, frame, status:"pending" } };
const target = { ...targetRef, ...room, frame:{ ...frame, id:"room-frame" }, status:"validated" };
const fit = [[0,0,0],[1,0,0],[0,1,0],[0,0,1]];
const check = [[1,1,1],[2,1,1],[1,2,1],[1,1,2]];

async function run() {
  const bundle = await build({
    stdin:{ contents:`
      import { createRoot } from "react-dom/client";
      import { CaptureRegistration } from "./web-next/spatial-capture-registration";
      import { translate } from "./web-next/messages";
      const request = (path, init) => window.mock(path, { method:init?.method, body:init?.body });
      createRoot(document.getElementById("app")).render(<CaptureRegistration resultPath=${JSON.stringify(resultPath)} mapRef={${JSON.stringify(sourceRef)}} request={request} t={translate("pl")}/>);
    `, resolveDir:root, loader:"tsx" }, jsx:"automatic", nodePaths:[join(host,"node_modules")],
    bundle:true, write:false, outdir:"out", define:{ "process.env.NODE_ENV":'"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const calls = [], errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.exposeFunction("mock", (path, init) => {
      const body = init.body ? JSON.parse(init.body) : undefined;
      calls.push({ path, method:init.method, body });
      if (path === resultPath + "/preview") return source;
      if (path === "/api/vision/v1/maps") return { maps:[target,
        { ...target, map_id:"foreign", room:"bedroom" },
        { ...target, map_id:"pending-map", status:"pending" },
      ] };
      if (path === resultPath + "/registration/preview") {
        assert.deepEqual(body.source, { ...sourceRef, frame_id:"capture-frame", unit:"m", metric_verified:false });
        assert.deepEqual(body.target, { ...targetRef, frame_id:"room-frame", unit:"m", metric_verified:true });
        for (const [group, points] of Object.entries({ fit, check })) {
          assert.deepEqual(body[group], points.map((point, i) => ({
            point_id:group + (i + 1), source_xyz:point, target_xyz:point, measurement_sha256:"e".repeat(64),
          })));
        }
        assert.equal(body.max_fit_error_m, .05);
        assert.equal(body.max_check_error_m, .1);
        const diagnostics = { residuals_m:[0,0,0,0], median_m:0, max_m:0 };
        return { version:1, method:"se3", status:"pending", reason:"metric_basis_unverified", request_sha256:"d".repeat(64),
          source:body.source, target:body.target, rotation:[[1,0,0],[0,1,0],[0,0,1]], translation_m:[0,0,0], fit:diagnostics, check:diagnostics };
      }
      throw new Error("Unexpected request " + path);
    });
    await page.route("http://fixture/", route => route.fulfill({ contentType:"text/html", body:'<div id="app"></div>' }));
    await page.goto("http://fixture/");
    await page.addScriptTag({ content:bundle.outputFiles.find(file => file.path.endsWith(".js")).text });
    const title = page.getByText("Dopasowanie przestrzenne SE(3)", { exact:true });
    await title.waitFor();
    assert.equal(calls.length, 0);
    await title.click();
    const select = page.getByLabel("Mapa docelowa");
    await select.waitFor();
    assert.equal(await select.locator("option").count(), 2);
    assert.equal(calls.length, 2);
    await select.selectOption({ value:JSON.stringify(Object.values(targetRef)) });
    const submit = page.getByRole("button", { name:"Oblicz dopasowanie" });
    assert.ok(await submit.isDisabled());
    for (const [group, points] of Object.entries({ FIT:fit, CHECK:check })) {
      const section = page.getByRole("group", { name:group, exact:true });
      const coordinates = section.locator("input[type=number]");
      const hashes = section.getByLabel("SHA-256 pomiaru");
      assert.equal(await coordinates.count(), 24);
      for (let i=0;i<points.length;i++) {
        for (let j=0;j<6;j++) await coordinates.nth(i*6+j).fill(String(points[i][j%3]));
        await hashes.nth(i).fill("e".repeat(64));
      }
    }
    assert.ok(await submit.isEnabled());
    await submit.click();
    const result = page.locator("[data-spatial-registration-status=pending]");
    await result.waitFor();
    const download = page.getByRole("link", { name:"Pobierz wynik JSON" });
    await download.waitFor();
    assert.match(await download.getAttribute("href"), /^blob:/);
    assert.equal(await result.locator("li").count(), 8);
    assert.equal(calls.length, 3);
    const fitGroup = page.getByRole("group", { name:"FIT", exact:true });
    await fitGroup.locator("input[type=number]").first().fill("2");
    assert.equal(await result.count(), 0);
    await fitGroup.getByLabel("SHA-256 pomiaru").first().fill("invalid");
    assert.ok(await submit.isDisabled());
    await title.click();
    await select.waitFor({ state:"detached" });
    assert.equal(calls.length, 3);
    assert.deepEqual(errors, []);
    console.log("Capture registration FIT/CHECK verified");
  } finally { await browser.close(); }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
