/* Offline editor contract and layout. The only transport is a recorded mock. */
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
      import { MissionPreview } from "./web-next/mission-preview";
      import { translate } from "./web-next/messages";
      import styles from "./web-next/vision.module.css";
      const root = createRoot(document.getElementById("app"));
      const request = async (path, init) => {
        if (path.endsWith("/missions/track")) window.trackingSignal = init.signal;
        const response = await window.mock(path, init);
        if (!response) throw Object.assign(new Error("invalid"), { status: 422 });
        return response;
      };
      window.render = lang => root.render(<div className={styles.panel}>
        <MissionPreview t={translate(lang)} request={request} lang={lang} frames={() => window.samples ?? []}/>
      </div>);
      window.render("pl");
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
    page.setDefaultTimeout(5000);
    const calls = [], errors = [], network = [];
    let release;
    let answer = new Promise(resolve => { release = resolve; });
    await page.exposeFunction("mock", (path, init) => {
      calls.push({ path, ...init, body: init.body && JSON.parse(init.body) });
      if (path.endsWith("/locations")) return {buildings:[
        {id:"home",name:"Dom", is_default:true, levels:[
          {id:"level",name:"I",is_default:true,rooms:[
            {id:"salon",name:"Salon",is_default:true}, {id:"kitchen",name:"Kuchnia"}
          ]}
        ]}
      ]};
      return answer;
    });
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => network.push(r.url()));
    await page.setContent('<main id="app"></main>');
    for (const output of bundle.outputFiles) {
      if (output.path.endsWith(".js")) await page.addScriptTag({ content: output.text });
      if (output.path.endsWith(".css")) await page.addStyleTag({ content: output.text });
    }

    await page.getByText("Planowanie misji offline").click();
    await page.getByText("Profil przykładowy").waitFor();
    const button = name => page.getByRole("button", { name, exact: true });
    const tile = xy => page.locator('button[aria-label^="' + xy + ' ·"]');
    const input = page.getByLabel(/Wczytaj misję|Mission laden/);
    const file = value => input.setInputFiles({
      name: "test.json", mimeType: "application/json", buffer: Buffer.from(value),
    });
    const plan = button("Wyznacz trasę");
    await page.getByLabel("Robot do symulacji").selectOption("loona");
    await page.getByLabel("Kierunek w A").selectOption("7");
    await button("A Start").click();
    await tile("1,1").click();
    await button("B Cel").click();
    await tile("3,1").click();
    await button("? Nieznane").click();
    await tile("7,4").click();
    await button(". Wolne").click();
    await tile("5,4").click();
    assert.equal(calls.length, 0);
    assert.equal(await page.locator("fieldset g").getAttribute("transform"), "translate(1.5 1.5) rotate(315)");
    const radius = Number(await page.locator("fieldset circle").getAttribute("r"));
    assert.ok(Math.abs(radius - 0.56) < 1e-8);
    await plan.click();
    assert.ok(await tile("1,1").isDisabled());
    assert.ok(await input.isDisabled());
    const start = { x: 1, y: 1, heading: 7 };
    const base = { mode: "offline", robot: "loona", start };
    release({ ...base, status: "route", route: {
      cells: [[1,1], [2,1], [3,1]], final_heading: 0, distance_m: 0.5, cost_s: 2.85,
    }});
    await page.getByText("0,5 m · 2,85 s · B →").waitFor();
    assert.equal(await page.locator("polyline").getAttribute("points"), "1.5,1.5 2.5,1.5 3.5,1.5");
    const mission = calls[0].body;
    assert.deepEqual(mission.start, start);
    assert.deepEqual(mission.goal, { x: 3, y: 1 });
    assert.equal(mission.grid[4], ".......?...");
    assert.equal(mission.robot, "loona");
    assert.equal(mission.profile.speed_m_s, 0.2);

    await button("# Przeszkoda").click();
    await tile("3,1").click();
    assert.equal(await page.locator("polyline").count(), 0);
    answer = { ...base, status: "blocked", reason: "goal_occupied" };
    await plan.click();
    await page.getByText("Punkt B jest zajęty przez przeszkodę.").waitFor();
    assert.equal(calls.at(-1).body.grid[1][3], "#");
    await button(". Wolne").click();
    await tile("3,1").click();
    await button("# Przeszkoda").click();
    await tile("2,1").click();
    answer = { ...base, status: "blocked", reason: "no_corridor" };
    await plan.click();
    await page.getByText("Brak przejezdnej trasy").waitFor();
    await page.setViewportSize({ width: 360, height: 740 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

    const view = { epoch: "s1", ptz_revision: "fixed", calibration: "c1" };
    const imported = {
      robot: "rider-pi", grid: Array(8).fill("........"), cell_m: 0.25, profile: mission.profile,
      pose: {
        robot: "rider-pi", reference: view, frame: view,
        camera: { width: 960, height: 720, fx: 600, fy: 600, cx: 480, cy: 360 },
        fit: [[0,0,180,60], [2,0,780,60], [2,2,780,660], [0,2,180,660]],
        controls: [[0.5,0.5,330,210], [1.5,0.5,630,210], [1,1.5,480,510]],
        mount: { tag_id: 7, size_m: 0.12, height_m: 0.2 }, tag_id: 7,
        corners: [[460,340], [500,340], [500,380], [460,380]],
        captured_ms: 100, uncertainty_ms: 10, now_ms: 150,
      },
      search: {
        target: { description: "kubek" }, regions: ["table"], now_ms: 150, started_ms: 50,
        views: [{ id: "v1", x: 4, y: 4, heading: 0, regions: ["table"] }],
      },
    };
    answer = {
      mode: "offline", robot: "rider-pi", start: { x: 4, y: 4, heading: 0 }, status: "observe_here",
      effective_radius_m: 0.32,
      search: { status: "observe", view_id: "v1", checked_regions: [], unseen_regions: ["table"] },
      route: { cells: [[4,4]], cost_s: 0, distance_m: 0, final_heading: 0 },
    };
    await file(JSON.stringify(imported));
    await page.getByText("Następna obserwacja · Widok v1").waitFor();
    assert.deepEqual(calls.at(-1).body, imported);
    assert.equal(await page.locator("button[data-tile]").count(), 0);
    assert.equal(await page.locator('span[data-tile="A"]').textContent(), "AB");
    assert.equal(await page.locator("fieldset circle").getAttribute("r"), "1.28");
    await page.getByText("Pozostałe obszary · table").waitFor();
    answer = { ...answer, status: "search", route: null, search: {
      status: "found", checked_regions: ["table"], unseen_regions: [],
      match: { candidate: { place: "stół", region: "table", bbox: [30,60,130,140] }, frame_ref: { source_id: "xiaomi", captured_ms: 140, width: 640, height: 480 } },
    }};
    await file(JSON.stringify(imported));
    await page.getByText("stół · xiaomi · 140 ms").waitFor();
    await page.getByText("Sprawdzone obszary · table").waitFor();
    assert.equal(await page.locator('[aria-label="Położenie w kadrze"] rect').getAttribute("height"), "80");
    await button("Wróć do edycji").click();
    assert.equal(await page.getByLabel("Robot do symulacji").inputValue(), "loona");
    answer = null;
    await file("{}");
    await page.getByRole("alert").waitFor();
    assert.equal(await page.locator("polyline").count(), 0);
    assert.equal(calls.length, 6);
    for (const call of calls) {
      assert.equal(call.path, "/api/vision/v1/missions/preview");
      assert.equal(call.method, "POST");
      assert.equal(call.headers["Content-Type"], "application/json");
    }
    const motion = require("../../docs/examples/mission-motion.json");
    answer = {
      mode: "offline", start: motion.mission.start, robot: motion.mission.robot, effective_radius_m: 0.1,
      strategy: "detour", status: "route", wait_total_s: 16.377, detour_total_s: 7.336,
      metrics: { distance_m: 2.162, total_s: 7.336, wait_s: 0, moving_fraction: 1,
        arcs: 2, intermediate_stops: 1, max_stop_distance_m: 0.121 },
      segments: [
        { kind: "line", start_m: [0.375,0.875], end_m: [0.625,0.875] },
        { kind: "arc", start_m: [0.625,0.875], end_m: [0.875,0.625], turn_deg: -90, radius_m: 0.25 },
        { kind: "arc", start_m: [0.875,0.625], end_m: [1.125,0.375], turn_deg: 90, radius_m: 0.25 },
        { kind: "line", start_m: [1.125,0.375], end_m: [2.375,0.375] },
        { kind: "pivot", start_m: [2.375,0.375], end_m: [2.375,0.375] },
        { kind: "line", start_m: [2.375,0.375], end_m: [2.375,0.875] },
      ],
    };
    await file(JSON.stringify(motion));
    await page.getByText("Objazd · 7,34 s · 2,16 m").waitFor();
    await page.getByText("Przejazd z czekaniem 16,38 s · Objazd 7,34 s").waitFor();
    await page.getByText("Przeszkoda tymczasowa (5, 3) · 12 s").waitFor();
    assert.equal(calls.at(-1).path, "/api/vision/v1/missions/motion");
    assert.deepEqual(calls.at(-1).body, motion);
    assert.equal(await page.locator("[data-temporary]").textContent(), "×");
    const path = await page.locator("[data-motion-path]").getAttribute("d");
    assert.ok(path.startsWith("M 1.5 3.5 L 2.5 3.5"));
    assert.ok(path.includes("A 1 1 0 0 0 3.5 2.5"));
    assert.ok(path.includes("A 1 1 0 0 1 4.5 1.5"));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.evaluate(() => window.render("en"));
    await page.getByText("Detour · 7.34 s · 2.16 m").waitFor();
    await page.evaluate(() => window.render("de"));
    await page.getByText("Umweg · 7,34 s · 2,16 m").waitFor();

    for (const [reason, message] of [
      ["travel_time_exceeds_budget", "Die Fahrt würde das Zeitlimit der Suche überschreiten."],
      ["no_motion_candidate", "Kein Manöver für dieses Profil gefunden."],
    ]) {
      answer = { ...answer, reason, status: "no_route", segments: [], metrics: null, strategy: null };
      await file(JSON.stringify(motion));
      await page.getByText(message).waitFor();
      assert.equal(await page.locator("[data-motion-path]").count(), 0);
    }
    const explore = require("../../docs/examples/mission-explore.json");
    answer = { mode: "offline", preview: {
      mode: "offline", robot: explore.mission.robot, start: explore.mission.start, status: "search",
      search: { status: "found", checked_regions: ["okno"], unseen_regions: ["stol"],
        match: { candidate: { place: "Fenster" }, frame_ref: { source_id: "loona", captured_ms: 1900 } } },
    }};
    await file(JSON.stringify(explore));
    await page.getByText("Objekt gefunden").waitFor();
    await page.getByText("Fenster · loona · 1900 ms").waitFor();
    assert.equal(calls.at(-1).path, "/api/vision/v1/missions/explore");
    assert.deepEqual(calls.at(-1).body, explore);
    assert.equal(await page.locator("[data-motion-path], [data-temporary]").count(), 0);
    await button("Zurück zum Editor").click();
    await button("Route planen").waitFor();
    await page.evaluate(() => window.render("pl"));
    await button("Przywróć przykład").click();
    await page.getByLabel("Kierunek w B").selectOption("6");
    await button("T Przeszkoda tymczasowa").click();
    await tile("4,2").click();
    await page.getByLabel("Czas blokady (s)").fill("8");
    assert.equal(await plan.count(), 0);
    answer = { ...base, robot: "rider-pi", start: motion.mission.start, status: "no_route", segments: [] };
    await button("Symuluj przejazd").click();
    await page.getByText("Brak trasy do symulacji").waitFor();
    assert.equal(calls.at(-1).path, "/api/vision/v1/missions/motion");
    assert.equal(calls.at(-1).body.mission.goal.heading, 6);
    assert.deepEqual(calls.at(-1).body.obstacle, { x: 4, y: 2, clear_s: 8 });
    await tile("4,2").click();
    assert.equal(await page.locator("[data-temporary]").count(), 0);
    await page.getByLabel("Zadanie").selectOption("find");
    assert.equal(await page.locator('[data-tile="B"]').count(), 0);
    const next = button("Wybierz następny widok");
    assert.ok(await next.isDisabled());
    await page.getByLabel("Opis przedmiotu").fill(" kubek ");
    await page.getByLabel("Kierunek widoku").selectOption("2");
    await tile("3,1").click();
    await tile("7,1").click();
    const view1 = { x: 3, y: 1, heading: 2 };
    const view2 = { x: 7, y: 1, heading: 2 };
    answer = { ...base, robot: "rider-pi", start: motion.mission.start, status: "route",
      route: { cells: [[1,3],[2,2],[3,1]], final_heading: 2, distance_m: 0.71, cost_s: 3.5 },
      search: { status: "observe", view_id: "v1", checked_regions: [], unseen_regions: ["v1","v2"] } };
    await next.click();
    await button("Symuluj zasłonięcie").waitFor();
    assert.equal(calls.at(-1).body.goal, undefined);
    assert.deepEqual(calls.at(-1).body.search.target, { description: "kubek" });
    assert.equal(calls.at(-1).body.search.views[1].heading, 2);
    answer = { ...answer, start: view1, search: { ...answer.search, view_id: "v2" } };
    await button("Symuluj zasłonięcie").click();
    await tile("7,1").and(page.locator("[data-next]")).waitFor();
    assert.deepEqual(calls.at(-1).body.start, view1);
    assert.deepEqual(calls.at(-1).body.search.history, [{ view_id: "v1", checked_ms: 4500, checked_regions: [] }]);
    answer = { ...answer, start: view2, status: "search", route: null,
      search: { status: "incomplete", checked_regions: ["v2"], unseen_regions: ["v1"] } };
    await button("Symuluj brak celu").click();
    await page.getByText("Nie sprawdzono całego obszaru").waitFor();
    assert.deepEqual(calls.at(-1).body.search.history[1].checked_regions, ["v2"]);
    const id = "a".repeat(32);
    const end = answer;
    answer = { objects: [{ object_id: id, display_id: "1", display_name: "Kubek", state: "active" }], next_cursor: null };
    await button("Wybierz z katalogu").click();
    await page.getByRole("combobox", { name: "Wybierz z katalogu" }).selectOption(id);
    assert.equal(calls.at(-1).path, "/api/vision/v1/objects");
    assert.equal(calls.at(-1).method, "GET");
    answer = end;
    await next.click();
    await page.getByText("Nie sprawdzono całego obszaru").waitFor();
    assert.deepEqual(calls.at(-1).body.search.target, { object_id: id });
    assert.deepEqual(calls.at(-1).body.search.history, []);
    const capture = button("Pobierz widoczny kadr · xiaomi");
    await capture.click();
    await page.getByText(/Potrzebny jest jeden/).waitFor();
    await page.evaluate(() => {
      const meta = { source_id: "xiaomi", width: 320, height: 240, sequence: 8, session_id: "s1", captured_ms: 10 };
      window.samples = [{ ...meta, images: { rgb: document.createElement("canvas").toDataURL() },
        frame_ref: { ...meta, modality: "rgb", sha256: "c".repeat(64), sequence: 7 } }];
    });
    await capture.click();
    assert.equal(await page.getByLabel("Położenie w kadrze").count(), 0);
    await page.evaluate(() => { window.samples[0].frame_ref.sequence = 8; });
    await capture.click();
    const image = button("Położenie w kadrze");
    await image.focus();
    await image.press("Enter");
    await image.press("Shift+ArrowRight");
    await image.press("Shift+ArrowRight");
    await image.press("ArrowRight");
    await image.press("Shift+ArrowDown");
    await image.press("Shift+ArrowDown");
    await image.press("Space");
    assert.equal(await image.locator("rect").getAttribute("width"), "21");
    assert.equal(await image.locator("rect").getAttribute("height"), "20");
    await image.click({ position: { x: 20, y: 20 } });
    assert.ok(await next.isDisabled());
    await image.click({ position: { x: 75, y: 70 } });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await next.click();
    await page.getByText("Nie sprawdzono całego obszaru").waitFor();
    assert.ok(calls.at(-1).body.search.target.selection_id.startsWith("roi." + "c".repeat(64)));
    assert.equal(JSON.stringify(calls.at(-1).body).includes("base64"), false);
    const analyze = button("Analizuj kolejne klatki");
    const overlay = page.getByLabel("Bieżąca analiza obrazu");
    await button("Wycinek podłogi").click();
    const pick = async (x, y) => {
      const size = await image.boundingBox();
      await image.click({ position: { x: x * size.width, y: y * size.height } });
    };
    await pick(.2, .2); await pick(.21, .22);
    await page.getByRole("alert").filter({ hasText: "Sprawdź wielkość" }).waitFor();
    assert.equal(await analyze.count(), 0);
    await pick(.18, .24); await pick(.82, .72);
    assert.equal(await analyze.count(), 0);
    await pick(.4, .45); await pick(.52, .55);
    await button("Pobierz widoczny kadr · rider").click();
    await page.getByText(/Potrzebny jest jeden/).waitFor();
    assert.equal(await image.locator("rect").count(), 3);
    assert.ok(await next.isEnabled());
    await analyze.click();
    let finishPreview;
    answer = new Promise(resolve => { finishPreview = resolve; });
    await next.click();
    await button("Zatrzymaj analizę").waitFor({ state: "detached" });
    assert.ok(await next.isDisabled());
    finishPreview(end);
    await analyze.waitFor();
    const before = calls.length;
    await analyze.click();
    await page.waitForTimeout(430);
    assert.equal(calls.length, before);
    const frame = async (sequence, code) => page.evaluate(([sequence, code]) => {
      const old = window.samples[0];
      const meta = { sequence, captured_ms: sequence * 100 };
      window.samples = [{ ...old, ...meta, frame_ref: { ...old.frame_ref, ...meta, sha256: code.repeat(64) } }];
      return window.samples[0].frame_ref;
    }, [sequence, code]);
    const reference = await page.evaluate(() => window.samples[0].frame_ref);
    answer = { mode: "advisory", frame_ref: { ...reference, sequence: 9, captured_ms: 900, sha256: "d".repeat(64) },
      recognition: { bbox: [40,40,90,90], status: "matched", score: .95, consecutive: 1, stable: false },
      floor: { grid: Array(7).fill(".#?????????"), status: "tracking" } };
    await frame(9,"d");
    await overlay.waitFor();
    assert.equal(await overlay.locator("rect").count(),78);
    assert.equal(calls.at(-1).path, "/api/vision/v1/missions/track");
    const first = calls.at(-1).body;
    assert.deepEqual(first.reference.frame_ref, reference);
    assert.ok(first.bbox && first.area && first.seed && !first.previous);
    assert.equal(first.reference.rgb.includes("data:"), false);
    await frame(10, "d");
    await page.waitForTimeout(500);
    assert.equal(calls.length, before+1);
    answer = { ...answer, frame_ref: { ...reference, sequence: 11, captured_ms: 1100, sha256: "e".repeat(64) },
      recognition: { status: "lost", score: .12, consecutive: 0, stable: false, bbox: null },
      floor: { grid: Array(7).fill("???????????"), status: "view_changed" } };
    await frame(11,"e");
    await page.getByText("Kamera się przesunęła.", {exact:false}).waitFor();
    assert.equal(await overlay.locator("rect").count(),77);
    assert.equal(calls.at(-1).body.previous.frame_ref.sequence,9);
    await overlay.waitFor({state:"detached"});
    await button("Zatrzymaj analizę").click();
    await frame(12,"f");
    await page.waitForTimeout(500);
    assert.equal(calls.length,before+2);
    await analyze.click();
    await page.getByText("Planowanie misji offline").click();
    await frame(13,"a");
    await page.waitForTimeout(500);
    await page.getByText("Planowanie misji offline").click();
    await analyze.waitFor();
    assert.equal(calls.length,before+2);
    const add = button("Dodaj ujęcie · xiaomi");
    await add.click();
    await button("Anuluj dodawanie").click();
    await add.click();
    await pick(.2, .2); await pick(.5, .6);
    await page.getByText("Wzorzec 2 · xiaomi").waitFor();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await add.click();
    await page.getByText(/Potrzebny jest jeden/).waitFor();
    await analyze.click();
    await page.waitForTimeout(100);
    answer = { ...answer, frame_ref: { ...reference, sequence: 14, captured_ms: 1400, sha256: "b".repeat(64) },
      recognition: { bbox: [40,40,90,90], status: "matched", score: .95, consecutive: 1, stable: false, view_index: 1 } };
    await frame(14,"b");
    await overlay.waitFor();
    await page.getByText(/×1 · Wzorzec 2/).waitFor();
    const added = calls.at(-1).body;
    assert.equal(added.gallery.length, 1);
    assert.equal(added.gallery[0].frame_ref.sequence, 13);
    assert.ok(added.gallery[0].bbox && added.seed && !added.previous);
    await button("Ustaw jako bazę i wyczyść mapę").click();
    await analyze.waitFor();
    assert.equal(await image.locator("rect").count(), 1);
    assert.equal(await overlay.count(),0);
    await add.click();
    await pick(.2, .2); await pick(.5, .6);
    assert.equal(await add.count(),0);
    await button("Usuń ujęcie").first().click();
    await button("Usuń ujęcie").click();
    assert.equal(await button("Usuń ujęcie").count(), 0);
    // Loss of the unique stream cancels the request even if the transport ignores abort.
    const tracked = answer;
    for (const [sequence, change] of [[15, "missing"], [16, "duplicate"], [17, "session"], [18, "native"]]) {
      let finishTrack;
      answer = new Promise(resolve => { finishTrack = resolve; });
      await page.evaluate(() => { window.trackingSignal = null; });
      await analyze.click();
      await button("Zatrzymaj analizę").waitFor();
      const sent = await frame(sequence, String(sequence - 14));
      await page.waitForFunction(() => window.trackingSignal);
      assert.equal(calls.at(-1).body.previous, undefined);
      await page.evaluate(change => {
        window.original = window.samples;
        const f = window.samples[0];
        window.samples = change === "missing" ? [] : change === "duplicate" ? [f, f] :
          change === "native" ? [{ ...f, frame_ref: { ...f.frame_ref, source_frame: {
            camera_session: "cam", sequence: 1, pipeline_revision: 1, transport_epoch: 1,
            frame_id: "cam-1", sha256: "f".repeat(64),
          } } }] :
          [{ ...f, session_id: "s2", frame_ref: { ...f.frame_ref, session_id: "s2" } }];
      }, change);
      if (change === "session") finishTrack({ ...tracked, frame_ref: sent });
      await page.getByText(/Brak wyniku. Sprawdź podgląd/).waitFor();
      if (change !== "session") {
        assert.ok(await page.evaluate(() => window.trackingSignal.aborted));
        finishTrack({ ...tracked, frame_ref: sent });
      }
      await analyze.waitFor();
      assert.equal(await overlay.count(), 0);
      await page.evaluate(() => { window.samples = window.original; });
    }
    await page.getByLabel("Robot do symulacji").selectOption("loona");
    assert.equal(await image.count(), 0);
    const replay = require("../../docs/examples/mission-replay.json");
    answer = { mode: "offline", robot: replay.mission.robot, status: "arrived", last_index: 5, reason: "observed_stop",
      plans: [-1,0].map(index => ({ index, route: {
        cells: [[index + 2,2],[5,2]], final_heading: 1, distance_m: 1, cost_s: 4,
      } })) };
    await file(JSON.stringify(replay));
    await page.getByText(/Postój w B potwierdzony/).waitFor();
    assert.equal(calls.at(-1).path, "/api/vision/v1/missions/replay");
    assert.equal(await page.locator("polyline").getAttribute("points"), "2.5,2.5 5.5,2.5");
    await page.getByLabel("Wersja trasy").selectOption("0");
    assert.equal(await page.locator("polyline").getAttribute("points"), "1.5,2.5 5.5,2.5");
    answer = { ...answer, start: replay.mission.start, effective_radius_m: .245 };
    await file(JSON.stringify({ ...replay, mission: { ...replay.mission, start: undefined, pose: {} } }));
    await page.getByText(/Postój w B potwierdzony/).waitFor();
    await page.getByLabel("Wersja trasy").selectOption("0");
    assert.equal(await page.locator("polyline").getAttribute("points"), "1.5,2.5 5.5,2.5");
    assert.equal(Number(await page.locator("svg g circle").getAttribute("r")), .245 / replay.mission.cell_m);
    answer = { ...answer, plans: [], status: "halted", last_index: -1, reason: "goal_occupied" };
    await file(JSON.stringify(replay));
    await page.getByText(/Przerwano analizę przejazdu/).waitFor();
    assert.equal(await page.locator("polyline").count(), 0);
    const models = button("Modele pokoju · Quest i H40");
    assert.ok(!calls.some(c => c.path.endsWith("/locations")));
    answer = {binding_revision:9, truncated:false, sources:[
      {kind:"h40", map_id:"vac", revision:"r1", sha256:"a".repeat(64), status:"preview", reason:"pending_map",
       origin:[40,30], grid:["ooo","o?o","??+"], cells:6, components:2, unknown_cells:6, route_cells:0},
      {kind:"quest", map_id:"floor", revision:"r2", sha256:"b".repeat(64), status:"preview", reason:"pending_map",
       outline:[[0,0],[2,0],[2,3],[0,3]], area_m2:6, perimeter_m:10},
    ]};
    await models.click();
    await page.getByText("Nieznana zajętość · 6 / 6").waitFor();
    assert.equal(calls.at(-1).path,"/api/vision/v1/missions/room-evidence");
    assert.deepEqual(calls.at(-1).body,{building_id:"home",level_id:"level",room_id:"salon"});
    assert.equal(await page.locator("polygon").count(),1);
    const zone=page.getByRole("button",{name:/^Wskaż A i B/});
    await zone.focus();
    await zone.press("ArrowLeft");
    await zone.press("Enter");
    await zone.press("ArrowRight");
    await zone.press("ArrowRight");
    await zone.press("Enter");
    await page.getByText(/Pola do sprawdzenia · 5/).waitFor();
    await zone.press("Enter");
    await zone.press("ArrowDown");
    await zone.press("Enter");
    await page.getByText(/Brak połączenia w obrębie strefy/).waitFor();
    await zone.press("ArrowLeft");
    await zone.press("Enter");
    await page.getByText("Punkt poza wybraną strefą.").waitFor();
    const compare=button("Porównaj korytarze");
    const profile={cells:9, mask:["ooo","ooo","ooo"], path:[], margin_m:.03, reason:"hypothesis", distance_m:null};
    const mockMask={origin:[40,30],step:1,occupied:["???","???","???"],
      profiles:[{...profile,robot:"rider-pi",radius_m:.14},{...profile,robot:"loona",radius_m:.11}]};
    answer=mockMask;
    await compare.first().click();
    const picker=page.getByRole("button",{name:/^Wybierz A i B na mapie/});
    await picker.waitFor();
    assert.equal(calls.at(-1).path,"/api/vision/v1/missions/room-corridors");
    assert.deepEqual(calls.at(-1).body,{
      room:{building_id:"home",level_id:"level",room_id:"salon"},binding_revision:9,source_index:0,
      map:{map_id:"vac",revision:"r1",sha256:"a".repeat(64)},h40_cell_m:.05,
    });
    answer={...mockMask,profiles:[{...mockMask.profiles[0],reason:"goal_clearance"},
      {...mockMask.profiles[1],path:[[41,31],[42,31]],distance_m:.05}]};
    await picker.focus();
    await picker.press("Enter");
    await picker.press("ArrowRight");
    await picker.press("Enter");
    await page.getByText(/za mało miejsca w B/).waitFor();
    assert.ok(await picker.evaluate(el => document.activeElement === el));
    await page.getByText("x 2, y 1", { exact: true }).waitFor();
    assert.deepEqual(calls.at(-1).body.start,[41,31]);
    assert.deepEqual(calls.at(-1).body.goal,[42,31]);
    assert.equal(await picker.locator("polyline").getAttribute("points"),"1.5,1.5 2.5,1.5");
    await page.getByRole("combobox",{name:"Widok",exact:true}).selectOption("rider-pi");
    assert.equal(await picker.locator("polyline").count(),0);
    answer=mockMask;
    await page.getByLabel("Założona długość pola").selectOption("40");
    await page.getByText(/możliwe położenia środka/).waitFor();
    assert.equal(calls.at(-1).body.h40_cell_m,.04);
    assert.ok(!calls.at(-1).body.start);
    await button("Wróć do modelu").click();
    answer={...mockMask,origin:[-.5,1.5],step:.05};
    await compare.last().click();
    await picker.waitFor();
    assert.equal(calls.at(-1).body.source_index,1);
    assert.ok(!("h40_cell_m" in calls.at(-1).body));
    await picker.focus();
    await picker.press("Enter");
    await picker.press("ArrowUp");
    await picker.press("Enter");
    await picker.waitFor();
    await page.getByText(/B .*1.500/).waitFor();
    assert.deepEqual(calls.at(-1).body.start,[-.45,1.55]);
    assert.deepEqual(calls.at(-1).body.goal,[-.45,1.5]);
    let finish;
    answer=new Promise(resolve => {finish=resolve;});
    await button("Odśwież modele").click();
    await page.getByText("Trwa analiza…").waitFor();
    await page.waitForTimeout(50);
    assert.equal(await zone.count(),0);
    answer={binding_revision:10,sources:[]};
    await page.getByLabel("Pomieszczenie",{exact:true}).selectOption("kitchen");
    await page.getByText("Brak map przypisanych do tego pokoju.").waitFor();
    assert.equal(calls.at(-1).body.room_id,"kitchen");
    finish(null);
    await page.waitForTimeout(50);
    assert.equal(await page.getByText("Nie udało się odczytać modelu.").count(),0);
    answer=null;
    await button("Odśwież modele").click();
    await page.getByText("Nie udało się odczytać modelu.").waitFor();
    await models.click();
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log("Mission preview OK: grid editing, locked requests, routing, blocked states, pose + search, 422, mobile, motion, explore, target selection, live tracking, grid expiry, view history, replay, room maps + connectivity, PL/EN/DE");
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
