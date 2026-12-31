const assert = require("node:assert/strict");

/** Exercise the shared-space tab with synthetic API records and no device. */
module.exports = async function testSharedSpace(page, base) {
  const path = base + "/api/vision/v1/spaces";
  const mapPath = base + "/api/vision/v1/maps";
  const target = { map_id: "usb-reference", revision: "r1", sha256: "1".repeat(64) };
  const quest = { map_id: "quest-source", revision: "r2", sha256: "2".repeat(64) };
  const h40 = { map_id: "h40-source", revision: "r1", sha256: "3".repeat(64) };
  const unrelated = { map_id: "other-floor", revision: "r1", sha256: "4".repeat(64) };
  const maps = [
    {...target, building:"home", level:"ground", status: "validated", frame: {id: "room", unit: "m", handedness: "right", axes: ["right","forward","up"]}},
    {...unrelated, building:"imported-home", level:"imported-ground", status:"validated", frame:{id:"other",unit:"m",handedness:"right",axes:["right","forward","up"]}},
    {...quest, status: "validated", frame: {id: "quest", unit: "m", handedness: "right", axes: ["right","up","back"]}},
    {...h40, status: "pending", frame: {id: "h40", unit: "cell", handedness: "unknown", axes: ["column","row","plane_normal"]}},
  ];
  const registration = (source, id, status, targetMap = target) => ({
    registration_id: id.repeat(64), sha256: (id === "a" ? "b" : "c").repeat(64),
    source, target: targetMap, status, reason: status === "registered" ? "metric_controls" : "solver_pending",
  });
  const metric = registration(quest, "a", "registered");
  const diagnostic = registration(h40, "d", "pending");
  const differentTarget = registration(quest, "e", "registered", unrelated);
  const registrations = [metric, diagnostic, differentTarget];
  const detail = summary => ({
    registration_id: summary.registration_id, sha256: summary.sha256,
    record: {
      status: summary.status, reason: summary.reason, source_basis: summary === diagnostic ? "column_row" : "right_up_back",
      target_basis: "right_forward_up",
      submission: { schema_version: 1, building_id: "home", level_id: "ground", origin: "measured",
        evidence_sha256: "f".repeat(64), qualification: summary === diagnostic ? null : {
          minimum_xy_m: [-2,-2], maximum_xy_m: [2,2], error_bound_m: 0.05,
        },
      },
      result: { source: summary.source, target: summary.target, method: summary === diagnostic ? "sim2_diagnostic" : "se2",
        status: summary === diagnostic ? "pending" : "validated", reason: "independent_metric_controls",
        rotation: [[0,-1],[1,0]], translation_m: [5,2], scale: summary === diagnostic ? .25 : 1,
        fit: { median_m: 0.02, max_m: 0.03, residuals_m: [.02,.03,.01,.02] },
        check: { median_m: 0.03, max_m: 0.04, residuals_m: [.02,.03,.04] },
      }
    },
  });
  const digest = "f".repeat(64);
  const initial = {
    schema_version: 1, space_id: "floor", revision: "r1", previous_revision: null, created_ms: 1000,
    building_id: "home", level_id: "ground", target,
    registrations: [metric.registration_id, diagnostic.registration_id],
  };
  const makeSpace = (request, sha256) => ({
    sha256, record: {request, target_basis: "right_forward_up",
      status: request.registrations.includes(diagnostic.registration_id) ? "pending" : "qualified",
      members: [
        { reference: target, frame_id: "room", basis: "right_forward_up", layer_count: 1,
          registration_id: null, registration_sha256: null, status: "reference", reason: "metric_reference", vertical_reference: "native" },
        ...request.registrations.map(id => {
          const item = registrations.find(item => item.registration_id === id);
          return { reference: item.source, frame_id: item === diagnostic ? "h40" : "quest",
            basis: item === diagnostic ? "column_row" : "right_up_back", layer_count: 1, registration_id: item.registration_id,
            registration_sha256: item.sha256, status: item.status, reason: item.reason, vertical_reference: "native" };
        }),
      ]
    }
  });
  const spaces = [makeSpace(initial, digest)];
  let failList = true;
  let failRegistration = true;
  let retrySpace = true;
  let wrongSpaceResponse = true;
  let firstSubmission;
  const requests = [];
  const mapsRoute = route => route.fulfill({ json: { maps }});
  const spacesRoute = async route => {
    const req = route.request();
    const url = req.url();
    requests.push([req.method(), url]);
    if (url === path && req.method() === "GET") {
      if (failList) { failList = false; return route.fulfill({status: 503}); }
      return route.fulfill({json: {spaces}});
    }
    if (url === path && req.method() === "POST") {
      const request = req.postDataJSON();
      assert.equal(req.headers()["content-type"], "application/json");
      assert.deepEqual(request.target, target);
      assert.deepEqual(request.registrations, [metric.registration_id]);
      assert.equal(request.space_id, "floor");
      assert.equal(request.revision, "r2");
      assert.equal(request.previous_revision, "r1");
      assert.equal(request.building_id, "home");
      assert.equal(request.level_id, "ground");
      if (retrySpace) {
        retrySpace = false; firstSubmission = request;
        return route.fulfill({ status: 503 });
      }
      assert.deepEqual(request, firstSubmission, "retry preserves created_ms");
      if (wrongSpaceResponse) {
        wrongSpaceResponse = false;
        return route.fulfill({json: makeSpace({...request, building_id: "other"}, "9".repeat(64))});
      }
      const saved = makeSpace(request, "8".repeat(64));
      spaces.push(saved);
      return route.fulfill({json: saved});
    }
    if (url === path + "/registrations" && req.method() === "GET") return route.fulfill({json: {registrations}});
    if (url === path + "/registrations" && req.method() === "POST") {
      assert.equal(req.postDataJSON().schema_version, 1);
      assert.equal(req.headers()["content-type"], "application/json");
      if (failRegistration) { failRegistration = false; return route.fulfill({status: 422}); }
      return route.fulfill({json: detail(metric)});
    }
    const selected = registrations.find(item => url === path + "/registrations/" + item.registration_id);
    if (selected && req.method() === "GET") return route.fulfill({json: detail(selected)});
    throw Error("Unexpected shared-space request: " + req.method() + " " + url);
  };
  await page.route(mapPath, mapsRoute);
  await page.route(path + "**", spacesRoute);
  const click = name => page.getByRole("button", {name, exact: true}).click();
  try {
    assert.equal(requests.length, 0, "shared catalogue loads only when opened");
    await click("Wspólna przestrzeń");
    await page.getByText("Nie udało się odczytać katalogu przestrzeni.", {exact: false}).waitFor();
    await click("Odśwież wspólną przestrzeń");
    await page.locator("[data-space-status=pending]").waitFor();
    assert.equal(await page.locator("[data-space-member]").count(), 3);
    await page.locator("[data-space-member=pending]").getByRole("button", {name: "Pokaż rejestrację"}).click();
    await page.locator("[data-space-registration=pending]").waitFor();
    await page.locator("[data-space-registration=pending]").getByText("sim2_diagnostic", {exact: false}).waitFor();

    const observation = {
      space_id: "floor", space_revision: "r1", space_sha256: digest, source_map: quest, observation_sha256: "6".repeat(64),
      status: "qualified", reason: "horizontal_projection", minimum_xy_m: [4,2], maximum_xy_m: [5,3],
      position_error_bound_m: .06, registration_sha256: metric.sha256,
    };
    const obsInput = page.getByLabel("Lokalny wynik M07 (.json)");
    const file = (name, value) => ({name, mimeType: "application/json", buffer: Buffer.from(JSON.stringify(value))});
    const beforeObs = requests.length;
    await obsInput.setInputFiles(file("stale.json", {...observation, space_sha256: "0".repeat(64)}));
    await page.getByText("Wynik M07 jest nieprawidłowy", {exact: false}).waitFor();
    await obsInput.setInputFiles(file("qualified.json", observation));
    await page.locator("[data-space-observation=qualified]").waitFor();
    await obsInput.setInputFiles(file("unknown.json", {...observation, status: "unknown", reason: "observation_not_qualified",
      minimum_xy_m: null, maximum_xy_m: null, position_error_bound_m: null, registration_sha256: null}));
    await page.locator("[data-space-observation=unknown]").waitFor();
    assert.equal(requests.length, beforeObs, "offline observation review performs no API mutation");

    await page.getByLabel("Plik RegistrationSubmission (.json)").setInputFiles(file("registration.json", {schema_version: 1}));
    await click("Zapisz rejestrację");
    await page.getByText("Operacja nie powiodła się.", {exact: false}).waitFor();
    await click("Zapisz rejestrację");
    await page.locator("[data-space-registration=registered]").waitFor();

    const editor = page.locator("section").filter({has: page.getByRole("heading", {name: "Nowa rewizja wspólnej przestrzeni", exact: true})}).last();
    await editor.getByLabel("Identyfikator przestrzeni", {exact: true}).fill("floor");
    await editor.getByLabel("Rewizja", {exact: true}).fill("r2");
    const targetSelect = editor.getByLabel("Mapa docelowa", {exact:true});
    await targetSelect.selectOption(JSON.stringify([unrelated.map_id,unrelated.revision,unrelated.sha256]));
    assert.equal(await editor.getByLabel("Budynek",{exact:true}).inputValue(),"imported-home");
    assert.equal(await editor.getByLabel("Poziom",{exact:true}).inputValue(),"imported-ground");
    await targetSelect.selectOption(JSON.stringify([target.map_id,target.revision,target.sha256]));
    await editor.getByLabel("Poprzednia rewizja", {exact: true}).selectOption("r1");
    assert.equal(await editor.getByRole("checkbox").count(), 2, "registration target bound exactly");
    await editor.getByLabel("quest-source / r2", {exact: false}).check();
    await click("Zapisz rewizję przestrzeni");
    await page.getByText("Operacja nie powiodła się.", {exact: false}).waitFor();
    await click("Zapisz rewizję przestrzeni");
    await page.getByText("Operacja nie powiodła się.", {exact: false}).waitFor();
    assert.equal(await page.locator("[data-space-status=qualified]").count(), 0, "mismatched scope must not be accepted");
    await click("Zapisz rewizję przestrzeni");
    await page.locator("[data-space-status=qualified]").waitFor();
    assert.equal(await page.locator("[data-space-member]").count(), 2);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile shared-space overflow");
    console.log("Shared space OK: catalog retry, exact registration and map revisions, M07 local qualification/unknown, durable save retry, mobile");
  } finally {
    await page.unroute(mapPath, mapsRoute);
    await page.unroute(path + "**", spacesRoute);
  }
};
