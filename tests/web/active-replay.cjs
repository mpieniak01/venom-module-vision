/* Local, read-only viewer of a replay fixture verified by Python. */
const { createRequire } = require("node:module");
const { readFileSync } = require("node:fs");
const { resolve, join } = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

async function run() {
  const bundle = await build({
    stdin: {
      contents: `
      import { createRoot } from "react-dom/client";
      import { ActiveReplayPreview } from "./web-next/active-replay-preview";
      import { translate } from "./web-next/messages";
      import { OrbitPreview } from "./web-next/spatial-orbit";
      const root = createRoot(document.getElementById("app"));
      const t = translate("pl");
      root.render(<ActiveReplayPreview t={t} />);
      window.testCombinedOrbit = () => root.render(<OrbitPreview
        layers={[{kind:"pointcloud",layer_id:"test",source_id:"quest",source_revision:"r1",
          frame_id:"quest-local",status:"pending",vertices:[[-1,-1,-1],[1,1,1]]}]}
        frame={{id:"quest-local",unit:"m",handedness:"right",axes:["right","up","back"]}}
        t={t}
        pose={{frame_id:"quest-local",tracking:"tracked",kind:"headset",position_m:[0,0,0],orientation:[0,0,0,1]}}
        guide={{minimum:[-.5,-.5,-.5],maximum:[.5,.5,.5],label:"ROI fixture"}} />);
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
    const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
    const network = [], errors = [];
    page.on("request", req => network.push(req.url()));
    page.on("pageerror", err => errors.push(err.message));
    await page.setContent('<main id="app"></main>');
    for (const output of bundle.outputFiles) {
      if (output.path.endsWith(".js")) await page.addScriptTag({ content: output.text });
      if (output.path.endsWith(".css")) await page.addStyleTag({ content: output.text });
    }
    await page.getByText("Rekonstrukcja offline", { exact: true }).click();
    const input = page.getByLabel("Wynik replay (.json)");
    const file = join(root, "tests/fixtures/active_replay_preview.json");
    const fixture = JSON.parse(readFileSync(file, "utf8"));
    await input.setInputFiles(file);
    const ready = page.locator("[data-active-replay=ready]");
    await ready.waitFor();
    assert.equal(await ready.locator("[data-replay-count=accepted]").textContent(), "2");
    assert.equal(await ready.locator("[data-replay-count=rejected]").textContent(), "1");
    assert.equal(await ready.locator("[data-replay-count=retry]").textContent(), "1");
    assert.equal(await ready.locator("[data-replay-count=static]").textContent(), "1");
    assert.equal(await ready.locator("[data-replay-count=uncertain]").textContent(), "1");
    assert.equal(await ready.locator("[data-replay-roi-count=static]").textContent(), "1");
    assert.equal(await ready.locator("[data-replay-roi-count=uncertain]").textContent(), "0");
    await ready.getByText("qualified_6dof_pose_required").waitFor();
    await ready.getByText("oczekuje na kwalifikację").waitFor();
    await ready.getByText("Pokrycie przestrzeni nieznane.", { exact: false }).waitFor();
    await ready.locator("[data-orbit-guide]").waitFor();
    const canvas = ready.locator("canvas[data-map-orbit]");
    await canvas.waitFor();
    const pixels = () => canvas.evaluate(element => {
      const data = element.getContext("2d").getImageData(0, 0, element.width, element.height).data;
      let green = 0, orange = 0;
      for (let i=0; i<data.length; i+=4) {
        if (data[i] === 80 && data[i+1] === 224 && data[i+2] === 195) green++;
        if (data[i] === 247 && data[i+1] === 173 && data[i+2] === 130) orange++;
      }
      return { green, orange };
    });
    let count = await pixels();
    assert(count.green > 0 && count.orange > 0, "both sensor overlays are drawn");
    const before = await canvas.evaluate(element => element.toDataURL());
    await ready.getByRole("button", { name: "Obrót w lewo" }).click();
    await page.waitForFunction(old => document.querySelector("canvas[data-map-orbit]").toDataURL() !== old, before);
    await ready.getByLabel(/^Woksele statyczne ·/).uncheck();
    await page.waitForFunction(() => {
      const canvas = document.querySelector("canvas[data-map-orbit]");
      const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      for (let i=0; i<data.length; i+=4) {
        if (data[i] === 80 && data[i+1] === 224 && data[i+2] === 195) return false;
      }
      return true;
    });
    count = await pixels();
    assert.equal(count.green, 0);
    assert(count.orange > 0, "uncertain overlay remains independently visible");
    await page.setViewportSize({ width: 375, height: 800 });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile replay overflow");

    async function choose(value) {
      await input.setInputFiles({ name: "replay.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(value)) });
    }
    const invalid = page.locator("[data-active-replay=invalid]");
    for (const change of [
      value => { value.status = "validated"; },
      value => { value.roi.frame_revision = "other"; },
      value => { value.roi.observed_voxels["static-depth"] = 0; },
      value => { value.receipts[0].static_integrated = 200; },
      value => { value.receipts[0].static_valid = 200; },
      value => { value.receipts[0].uncertain_valid = 0; },
      value => { value.reconstruction.observations[0].pose_ms += 36; },
      value => { value.receipts[2].reason = "capture_identity_conflict"; },
      value => { value.receipts[3].reason = "changed_reason"; },
      value => { value.reconstruction.voxels[0].point_m[0] = 10001; },
      value => { value.receipts[3].record_sha256 = "0".repeat(64); },
    ]) {
      const broken = structuredClone(fixture);
      change(broken);
      await choose(broken);
      await invalid.waitFor();
      assert.equal(await ready.count(), 0, "invalid file cleared old geometry");
    }
    const empty = structuredClone(fixture);
    empty.roi = null;
    empty.reconstruction.voxels = [];
    empty.reconstruction.observations = [];
    empty.uncertain_voxels = [];
    empty.receipts = [];
    await choose(empty);
    await ready.getByText("Brak zaobserwowanych wokseli.").waitFor();
    assert.equal(await canvas.count(), 0);
    assert.equal(await invalid.count(), 0);
    await page.getByRole("button", { name: "Zamknij podgląd" }).click();
    assert.equal(await ready.count(), 0);
    await input.setInputFiles(file);
    await ready.waitFor();
    await page.getByText("Rekonstrukcja offline", { exact: true }).click();
    await input.waitFor({ state: "detached" });
    // The shared renderer must still show a qualified heading with a dashed ROI guide.
    await page.evaluate(() => {
      const strokes = [];
      const prototype = CanvasRenderingContext2D.prototype;
      const stroke = prototype.stroke;
      prototype.stroke = function (...args) {
        strokes.push({ color: this.strokeStyle, dash: this.getLineDash() });
        return stroke.apply(this, args);
      };
      window.testStrokes = strokes;
      window.testCombinedOrbit();
    });
    await page.locator("[data-orbit-guide]").waitFor();
    await page.locator("[data-map-pose]").waitFor();
    await page.waitForFunction(() => window.testStrokes.some(stroke => stroke.color === "#ffdd57"));
    const strokes = await page.evaluate(() => window.testStrokes);
    assert(strokes.some(stroke => stroke.color === "#b9c9e6" && stroke.dash.length > 0),
      "ROI edges must be dashed");
    assert(strokes.some(stroke => stroke.color === "#ffdd57" && stroke.dash.length === 0),
      "qualified heading must remain solid");
    assert.deepEqual(network, [], "local replay must never make network requests");
    assert.deepEqual(errors, []);
    console.log("Active replay viewer OK: actual fixture, separate layers, ROI/unknown, orbit, errors, empty, local-only, mobile");
  } finally {
    await browser.close();
  }
}
run().catch(error => {
  console.error(error);
  process.exitCode = 1;
});