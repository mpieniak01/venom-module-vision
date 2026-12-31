/* Run with node tests/web/timeline.cjs. The transport is a local stub. */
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
      import { MissionTimeline } from "./web-next/mission-timeline";
      import { translate } from "./web-next/messages";
      import panel from "./web-next/vision.module.css";
      const root = createRoot(document.getElementById("app"));
      window.calls = [];
      const request = async (path, init) => {
        const data = JSON.parse(init.body);
        window.calls.push({ path, method: init.method, data });
        if (data.mode !== "rider_recon") throw Error("invalid_trace");
        return {
          ...data, moving_fraction: 0.5, moving_ms: 1000, unobserved_ms: 400,
          distance_m: 0.25, stop_count: 2, unplanned_stop_count: 1, unplanned_stops_per_m: 4,
          stop_ms_by_reason: {stabilization: 100, scan: 300, no_fresh_decision: 100, unknown: 100},
          pause_ms: {count:2, p50:200, p95:400, p99:400},
          decision_age_ms: {count:3, p50:140, p95:145, p99:145},
          decision_interval_ms: {count:2, p50:475, p95:850, p99:850},
          exposure_to_observation_ms: {count:2, p50:95, p95:170, p99:170},
          lease_margin_ms: {count:2, p50:-10, p95:150, p99:150}
        };
      };
      window.render = lang => root.render(<div className={panel.panel}>
        <MissionTimeline lang={lang} t={translate(lang)} request={request}/>
      </div>);
      window.render("pl");
      `,
      resolveDir: root, loader: "tsx",
    },
    jsx: "automatic", nodePaths: [join(host, "node_modules")],
    bundle: true, write: false, outdir: "out",
    define: { "process.env.NODE_ENV": '"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1100, height: 900 } });
    page.setDefaultTimeout(5000);
    const errors = [], network = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.route("**/*", route => { network.push(route.request().url()); return route.abort(); });
    await page.setContent('<main id="app"></main>');
    for (const output of bundle.outputFiles) {
      if (output.path.endsWith(".js")) await page.addScriptTag({ content: output.text });
      if (output.path.endsWith(".css")) await page.addStyleTag({ content: output.text });
    }
    await page.getByText("Płynność jazdy", {exact:true}).click();
    const input = page.getByLabel("Wczytaj ślad (.json)");
    const file = join(root, "docs/examples/mission-trace.json");
    const example = JSON.parse(readFileSync(file, "utf8"));
    await input.setInputFiles(file);
    await page.getByText("Skanowanie · 300 ms").waitFor();
    assert.deepEqual(await page.evaluate(() => window.calls),
      [{path: "/api/vision/v1/missions/trace", method: "POST", data: example}]);
    await page.getByText("Postój bez znanej przyczyny · 100 ms").waitFor();
    await page.getByText("Brak obserwacji · 400 ms").waitFor();
    await page.getByText("Żądanie STOP (3)").waitFor();
    assert.equal(await page.locator("[data-span]").count(), 7);
    assert.equal(await page.locator("[data-span=gap]").getAttribute("width"), "200");
    assert.equal(await page.locator("[data-lane=observed_ms]").getAttribute("d"), "M50 0V1M475 0V1");
    assert.equal(await page.locator("[data-lane=stop_requests_ms]").getAttribute("d"), "M245 0V1M700 0V1M850 0V1");
    assert.deepEqual(await page.locator("tbody tr").first().locator("td").allTextContents(), ["2", "200", "400", "400"]);
    await page.setViewportSize({width: 350, height: 820});
    for (const [lang, heading] of [["en","Motion timeline"], ["de","Fahrtverlauf"], ["pl","Płynność jazdy"]]) {
      await page.evaluate(lang => window.render(lang), lang);
      await page.getByText(heading, {exact:true}).waitFor();
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile overflow");
    }
    await page.getByRole("button", {name: "Zamknij podgląd"}).click();
    assert.equal(await page.locator("table").count(), 0);
    const upload = body => input.setInputFiles({ name: "trace.json", mimeType: "application/json", buffer: Buffer.from(body) });
    await upload("broken");
    await page.getByRole("alert").waitFor();
    assert.equal(await page.evaluate(() => window.calls.length), 1);
    await input.setInputFiles(file);
    await page.getByRole("table").waitFor();
    await upload(JSON.stringify({...example, mode: "invalid"}));
    await page.getByRole("alert").waitFor();
    assert.equal(await page.locator("table").count(), 0);
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log("Mission timeline PL/EN/DE OK, no external requests");
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
