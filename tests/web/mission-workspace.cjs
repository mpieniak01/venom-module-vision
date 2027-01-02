/* Qualified shared-room planning is offline; diagnostics retain local hypotheses. */
const { createRequire } = require("node:module");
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
      import { NavigationWorkspace, DiagnosticWorkspace } from "./web-next/mission-workspace";
      import { roomGrid } from "./web-next/mission-room-grid";
      import { translate } from "./web-next/messages";
      import styles from "./web-next/vision.module.css";
      const root = createRoot(document.getElementById("app"));
      const request = async (path, init) => {
        window.lastSignal = init?.signal;
        return window.mock(path, init?.body && JSON.parse(init.body));
      };
      window.roomGrid = roomGrid;
      window.render = ({room, context, occupancy, diagnostic, lang = "pl"}) =>
        root.render(<div className={styles.panel}>{diagnostic
        ? <DiagnosticWorkspace room={room} lang={lang} t={translate(lang)} request={request}/>
        : <NavigationWorkspace room={room} context={context} occupancy={occupancy} lang={lang} t={translate(lang)} request={request}/>}</div>);
      `,
      resolveDir: root, loader: "tsx",
    },
    jsx: "automatic", nodePaths: [join(host, "node_modules")],
    bundle: true, write: false, outdir: "out",
    define: { "process.env.NODE_ENV": '"production"' },
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
    page.setDefaultTimeout(5000);
    const calls = [], errors = [];
    let delay, release;
    await page.exposeFunction("mock", async (path, body) => {
      calls.push({ path, body });
      if (path.endsWith("/missions/room-evidence")) return { binding_revision: 1, sources: [], truncated: false };
      if (path.endsWith("/perception/map-maintenance")) return { schema_version: 1, mode: "dry_run", effects: "none", status: "no_change", changed_cell_count: 0 };
      if (path.endsWith("/perception/mobile-replay")) return { schema_version: 1, mode: "replay", effects: "none", rows: [{}] };
      if (path.startsWith("/api/vision/v1/objects?")) return {
        objects: [{ object_id: "object-demo", display_name: "Krzesło", state: "active",
          building_id: "home", level_id: "floor", room_id: "salon" }],
        next_cursor: null,
      };
      if (path.endsWith("/missions/motion")) return {
        mode: "offline", robot: body.mission.robot, status: "route", strategy: "wait",
        metrics: { distance_m: 1, total_s: 9, wait_s: 6, intermediate_stops: 1, max_stop_distance_m: .1 },
        segments: [{ kind: "line", start_m: [.3, .3], end_m: [.6, .3], radius_m: 0, turn_deg: 0 }],
      };
      if (delay) await delay;
      if (body.robot === "rider-pi") return { mode: "offline", robot: body.robot, status: "blocked", reason: "no_corridor" };
      const goal = body.goal || body.search.views[0];
      return { mode: "offline", robot: body.robot, status: "route",
        route: { cells: [[body.start.x, body.start.y], [goal.x, goal.y]], distance_m: 1, cost_s: 4, final_heading: 0 },
        search: body.search ? { status: "observe", view_id: goal.id } : null,
      };
    });
    page.on("pageerror", e => errors.push(e.message));
    await page.setContent('<main id="app"></main>');
    for (const output of bundle.outputFiles) {
      if (output.path.endsWith(".js")) await page.addScriptTag({ content: output.text });
      if (output.path.endsWith(".css")) await page.addStyleTag({ content: output.text });
    }

    const occupied = await page.evaluate(() => {
      const cells = Array(65 * 65).fill(0);
      cells[0] = 2; cells[4] = -1; cells[8] = 1;
      return window.roomGrid({ origin_xy_m: [2, -3], cell_m: .05, width: 65, height: 65, cells });
    });
    assert.equal(occupied.width, 33);
    assert.equal(occupied.factor, 2);
    assert.equal(occupied.display[0].slice(0, 5), "!.?.#");
    assert.equal(occupied.planner[0].slice(0, 5), "?.?.#");
    assert.equal(occupied.display[32], "?".repeat(33));
    const fine = await page.evaluate(() => window.roomGrid({ origin_xy_m: [2, -3], cell_m: .05,
      width: 84, height: 112, cells: Array(84 * 112).fill(0) }, 128));
    assert.deepEqual([fine.width, fine.height, fine.cell, fine.factor], [84, 112, .05, 1]);

    const room = { building: "home", level: "floor", room: "salon" };
    const ref = { space_id: "space", revision: "r1", sha256: "hash" };
    const context = {
      room: { building_id: "home", level_id: "floor", room_id: "salon" },
      context_revision: "rev1", shared_space_ref: ref, shared_space_status: "qualified", readiness: { reasons: [] },
    };
    const occupancy = { context_revision: "rev1", shared_space_ref: ref, status: "qualified", sources: [],
      grid: { origin_xy_m: [2, -3], cell_m: .25, width: 8, height: 8, cells: Array(64).fill(0) } };
    const render = value => page.evaluate(value => window.render(value), value);
    await render({ room, context: { ...context, shared_space_status: "pending", readiness:{reasons:["shared_space_missing", "qualified_occupancy_missing", "robot_pose_unknown"]} }, occupancy });
    await page.getByText(/^Brak wspólnej siatki/).waitFor();
    await page.getByText("Brak zakwalifikowanego wspólnego układu współrzędnych.", {exact:true}).waitFor();
    assert.equal(await page.getByText("shared_space_missing", {exact:true}).count(), 0);
    assert.equal(await page.getByRole("button", { name: "Porównaj oba roboty" }).count(), 0);
    assert.equal(calls.length, 0);
    await render({ room, context, occupancy });
    const picker = page.getByRole("button", { name: "Wskaż A oraz B na wspólnej mapie" });
    await picker.focus();
    await picker.press("Enter");
    await picker.press("ArrowRight");
    await picker.press("Enter");
    const compare = page.getByRole("button", { name: "Porównaj oba roboty" });
    await compare.click();
    await page.getByText("Trasa offline", { exact: true }).waitFor();
    assert.equal(calls.length, 2);
    assert.deepEqual(calls.map(call => call.body.robot), ["rider-pi", "loona"]);
    assert.deepEqual(calls[0].body.start, calls[1].body.start);
    assert.deepEqual(calls[0].body.goal, calls[1].body.goal);
    assert.deepEqual(calls[0].body.grid, calls[1].body.grid);
    assert.notEqual(calls[0].body.profile.radius_m, calls[1].body.profile.radius_m);
    assert.equal(await page.locator('[data-robot-route="loona"]').count(), 1);
    const showCentres = page.locator('[data-robot="loona"]').getByRole("button", { name: "Pokaż możliwe położenia środka" });
    await showCentres.click();
    await page.getByText(/^Podświetlenie uwzględnia/).waitFor();
    assert.equal(await showCentres.getAttribute("aria-pressed"), "true");
    await page.getByRole("button", { name: "Odtwórz trasę" }).click();
    assert.equal(await page.locator("[data-replay-cursor]").count(), 1);
    await page.getByRole("slider").press("End");
    await page.getByText("Krok odtwarzania · Loona · 2/2").waitFor();
    // Refreshing unchanged context keeps the draft hidden until evidence returns.
    await render({ room, context: null, occupancy: null });
    await page.getByText(/^Oczekiwanie na dane/).waitFor();
    assert.equal(await compare.count(), 0);
    await render({ room, context, occupancy });
    await compare.waitFor();
    assert.equal(await compare.isDisabled(), false);
    assert.equal(await page.locator("[data-replay-cursor]").isVisible(), true);
    await page.getByRole("button", { name: "Przeszkoda tymczasowa", exact: true }).click();
    await picker.focus(); await picker.press("ArrowLeft"); await picker.press("Enter");
    assert.equal(await compare.isDisabled(), true);
    await page.getByRole("button", { name: "Symuluj ruch offline" }).click();
    await page.getByText("Przejazd z czekaniem", { exact: true }).first().waitFor();
    await page.getByText("Przejazd z czekaniem", { exact: true }).nth(1).waitFor();
    const motionCalls = calls.filter(call => call.path.endsWith("/missions/motion"));
    assert.equal(motionCalls.length, 2);
    assert.deepEqual(motionCalls[0].body.obstacle, motionCalls[1].body.obstacle);
    await page.getByRole("button", { name: "Usuń przeszkodę" }).click();

    // Aborting a previous revision must also stop the second robot's preview.
    delay = new Promise(resolve => { release = resolve; });
    await compare.click();
    await page.waitForFunction(() => window.lastSignal && !window.lastSignal.aborted);
    const newContext = { ...context, context_revision: "rev2" };
    const newOccupancy = { ...occupancy, context_revision: "rev2" };
    await render({ room, context: newContext, occupancy: newOccupancy });
    await page.waitForFunction(() => window.lastSignal.aborted);
    release();
    delay = null;
    assert.equal(await compare.isDisabled(), true);
    const previewCalls = calls.filter(call => call.path.endsWith("/missions/preview"));
    assert.equal(previewCalls.length, 3);

    await page.getByLabel("Zadanie").selectOption("search");
    await page.getByRole("button", { name: "Wczytaj obiekty pokoju" }).click();
    await page.getByLabel("Cel z katalogu").selectOption("object-demo");
    await picker.focus(); await picker.press("Enter"); await picker.press("ArrowRight"); await picker.press("Enter");
    await page.getByRole("button", { name: "Wyznacz obserwację" }).click();
    await page.getByText("Trasa offline", { exact: true }).waitFor();
    assert.equal(calls.at(-1).body.search.target.object_id, "object-demo");
    assert.equal(calls.at(-1).body.search.views.length, 1);
    assert.equal(calls.at(-1).body.goal, undefined);
    const identity = JSON.stringify({ room: context.room, revision: newContext.context_revision, space: ref });
    const draft = { a: { x: 2, y: 2 }, heading: 0,
      search: { objectId: "object-demo", description: "", views: [{ x: 3, y: 2, heading: 0, id: "v1" }] } };
    const missionFile = page.getByLabel("Wczytaj misję (.json)");
    const uploadDraft = next => missionFile.setInputFiles({
      name: "room-plan.json", mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify({ version: 1, identity, draft: next })),
    });
    // Optional B still belongs to the room grid when a search draft supplies it.
    // Otherwise switching from search to drive would expose an invalid point.
    await uploadDraft({ ...draft, b: { x: 999, y: -1 } });
    const importError = page.getByText(/^Plik nie odpowiada bieżącej rewizji/);
    await importError.waitFor();
    assert.equal(await page.getByText("Trasa offline", { exact: true }).count(), 1);
    // A search can omit B, so the valid file clears prior errors/results.
    await uploadDraft(draft);
    await importError.waitFor({ state: "hidden" });
    assert.equal(await page.getByText("Trasa offline", { exact: true }).count(), 0);
    const { search, ...drive } = draft;
    await uploadDraft(drive);
    await importError.waitFor();
    await uploadDraft({ ...drive, b: { x: 4, y: 2 } });
    await importError.waitFor({ state: "hidden" });
    assert.equal(await compare.isDisabled(), false);

    // The saved room estimate supplies a default start and does not require
    // a separate qualified-space identity to plan from the shared model.
    const estimatedContext = { ...context, context_revision: "estimated-rev", shared_space_ref: null,
      shared_space_status: "estimated", readiness: { reasons: [], basis: "room_model_estimate", offline_planning: true },
      robots: [{source_id:"rider", pose_status:"fixed_start", pose:{point_id:"G", position_xy_m:[2.625,-2.375], heading_point_xy_m:[3,-2.375]}}] };
    await render({ room, context: estimatedContext, occupancy: { ...occupancy, context_revision:"estimated-rev", shared_space_ref:null, status:"estimated" } });
    await page.getByText("Domyślny start G · Rider-Pi i Loona · wybierz start A i cel B.").waitFor();
    await picker.focus(); await picker.press("ArrowRight"); await picker.press("Enter");
    await compare.click();
    await page.getByText("Trasa offline", { exact:true }).waitFor();
    assert.deepEqual(calls.at(-1).body.start, {x:2,y:2,heading:0});
    await page.getByRole("button", {name:"Przywróć start G"}).click();
    assert.equal(await compare.isDisabled(), true);
    await page.setViewportSize({ width: 320, height: 720 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= 320), true);

    await render({ room, diagnostic: true });
    await page.getByText("Brak map przypisanych do tego pokoju.").waitFor();
    assert.deepEqual(calls.at(-1).body, context.room);
    await page.getByRole("button", { name: "Laboratorium siatki" }).click();
    await page.getByText("Profil przykładowy", { exact: true }).waitFor();
    assert.equal(await page.getByText("Modele pokoju · Quest i H40").count(), 0);
    await page.getByRole("button", { name: "Ślad jazdy" }).click();
    await page.getByText("Płynność jazdy", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Rekonstrukcja sesji" }).click();
    await page.getByText("Rekonstrukcja offline", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Utrzymanie map" }).click();
    const evidenceFile = page.getByLabel("Wczytaj dowody (.json)");
    await evidenceFile.setInputFiles({ name: "evidence.json", mimeType: "application/json", buffer: Buffer.from("{}") });
    await page.getByRole("button", { name: "Przeanalizuj dowody offline" }).click();
    await page.getByText("no_change", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Dowody mobilne" }).click();
    await evidenceFile.setInputFiles({ name: "mobile.json", mimeType: "application/json", buffer: Buffer.from("{}") });
    await page.getByRole("button", { name: "Przeanalizuj dowody offline" }).click();
    await page.getByText("Zapisy 1", { exact: true }).waitFor();
    assert.equal(calls.some(call => call.path.endsWith("/locations") || call.path.includes("/dispatch")), false);
    assert.deepEqual(errors, []);
    console.log("Shared navigation workspace passed.");
  } finally { await browser.close(); }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
