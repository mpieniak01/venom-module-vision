const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");

module.exports = async function testWorldContext(page, base, maps) {
  const endpoint = base + "/api/vision/v1/perception/world-context?limit=50";
  const room = { building_id: "building-1", level_id: "level-1", room_id: "salon" };
  const reference = ({ map_id, revision, sha256 }) => ({ map_id, revision, sha256 });
  const active = reference(maps[0]);
  const mismatch = { ...active, sha256: "f".repeat(64), revision: "historical" };
  const calibration = {
    profile_id: "measured-profile", revision: 3, room, source_id: "xiaomi", plane_id: "cabinet", cabinet_region: "right_door",
    image_sha256: "a".repeat(64), width: 640, height: 360, capture_id: "capture-1", validation_kind: "natural", calibration_status: "validated",
    support_px: [[20, 40], [200, 40], [200, 180], [20, 180]], coordinate_frame: "cabinet-local",
    points: [{ pixel: [110, 110], plane_xy_m: [.25, .6] }], natural_error_cm: 3.2, projection_status: "local", sample_basis: "support_centroid",
    map_position_available: false, world_pose_available: false, fusion_allowed: false, position_error_bound_m: null,
  };
  const common = { revision: 2, assigned_room: "Salon", observed_room: room, last_seen_room: "Salon", confirmed_at: 1700000000000,
    observed_at: null, captured_ms: 12345, capture_clock: "session_relative", source_id: "xiaomi", source_name: "Xiaomi", room_conflict: false, room_candidates: [] };
  const frame_ref = { source_id: "xiaomi", device_id: "x1", session_id: "session-1", epoch: "e1", sequence: 4, sha256: "b".repeat(64) };
  const snapshot = {
    schema_version: 1, basis: "stored_evidence", status: "partial", world_fusion_available: false, issues: ["room_map_binding_unresolved"], truncated: ["objects"],
    active_map: active, maps, rooms: [{ ...room, name: "Salon" }], bindings_revision: 4,
    bindings: [{ map: active, room, zone_layer_id: null, zone_id: null, status: "exact", active: true },
      { map: mismatch, room, zone_layer_id: null, zone_id: null, status: "mismatch", active: false }],
    sources: [{ source_id: "xiaomi", name: "Xiaomi", streams: ["rgb"], motion: "fixed", availability: "unknown", synchronization: "unknown", world_pose_available: false }],
    calibrations: [calibration, { ...calibration, capture_id: "capture-2", coordinate_frame: null, projection_status: "unavailable", support_px: [], points: [], sample_basis: null }],
    objects: [
      { ...common, object_id: "local", name: "Czajnik", status: "recent", placement_status: "local", placement_map: active,
        placement: { map: active, frame_id: maps[0].frame.id, unit: maps[0].frame.unit, axes: maps[0].frame.axes, geometry: { kind: "point", point: [1, 2, 0] } },
        observation_evidence: { frame_ref, observation_id: "obs-1", geometry_status: "image_plane_only" }, observation_evidence_status: "stored" },
      { ...common, object_id: "conflict", name: "Kubek", status: "conflict", room_conflict: true, room_candidates: [{ ...room, name: "Salon" }],
        placement: null, placement_map: mismatch, placement_status: "map_mismatch", observation_evidence: null, observation_evidence_status: "unavailable" },
    ],
  };
  let mode = "initial";
  const replay = process.env.VISION_WORLD_REPLAY ? JSON.parse(readFileSync(process.env.VISION_WORLD_REPLAY, "utf8")).api : null;
  let unblockRefresh;
  const requests = [];
  const handle = async route => {
    requests.push(route.request().method());
    if (mode === "failed") {
      await new Promise(resolve => { unblockRefresh = resolve; });
      await route.fulfill({ status: 503 });
    } else await route.fulfill({ json: mode === "new" ? { ...snapshot, maps: maps.filter(map => map !== maps[1]), objects: [] } : mode === "replay" ? replay : snapshot });
  };
  await page.route(endpoint, handle);
  const panel = page.locator("[data-world-context]");
  const refresh = panel.getByRole("button", { name: "Odśwież dowody" });
  try {
    assert.equal(requests.length, 0, "world context fetched lazily");
    await page.getByRole("button", { name: "Model świata", exact: true }).click();
    await panel.locator("[data-world-status=partial]").waitFor();
    await panel.locator("canvas[data-map-kind]").waitFor();
    await panel.getByText("Wspólna pozycja metryczna nieustalona.", { exact: false }).waitFor();
    await panel.locator("[data-world-binding=mismatch]").getByText("rozbieżny odcisk lub rewizja", { exact: false }).waitFor();
    await panel.locator("[data-world-plane=capture-1]").getByText("3.2 cm", { exact: true }).waitFor();
    assert.equal(await panel.locator("[data-world-plane=capture-1] svg polygon").count(), 1);
    assert.equal(await panel.locator("[data-world-plane=capture-2] svg").count(), 0);
    await panel.locator("[data-world-plane=capture-1]").getByText("(110, 110) → (0.25, 0.6)").waitFor();
    await panel.locator("[data-world-object=local]").getByText("(1, 2, 0)").waitFor();
    await panel.locator("[data-world-object=local]").locator("summary").filter({ hasText: "Dowód obserwacji" }).click();
    await panel.getByText("SHA-256 " + frame_ref.sha256).waitFor();
    await panel.locator("[data-world-object=conflict]").getByText("rozbieżny odcisk lub rewizja", { exact: true }).waitFor();
    await panel.locator("[data-world-object=conflict]").getByText("SHA-256 " + mismatch.sha256).waitFor();
    const select = panel.getByLabel("Identyfikator", { exact: true });
    await select.selectOption(JSON.stringify([maps[1].map_id, maps[1].revision, maps[1].sha256]));
    await panel.locator("canvas[data-map-kind]").waitFor();
    mode = "failed";
    await refresh.click();
    assert.equal(await refresh.isDisabled(), true);
    assert.equal(await panel.locator("[data-world-object=local]").count(), 1, "retain previous evidence during refresh");
    assert.equal(await panel.locator("canvas[data-map-kind]").count(), 1, "retain map preview during refresh");
    while (!unblockRefresh) await new Promise(resolve => setTimeout(resolve, 10));
    unblockRefresh();
    await panel.getByRole("alert").getByText("Nie udało się odświeżyć. Pokazano ostatnią odczytaną migawkę.").waitFor();
    assert.equal(await panel.locator("[data-world-object=local]").count(), 1);
    mode = "new";
    await refresh.click();
    await panel.getByText("Wybrany skan jest niedostępny.", { exact: true }).waitFor();
    assert.equal(await panel.locator("canvas[data-map-kind]").count(), 0, "never silently replace removed selection");
    assert.equal(await panel.locator("[data-world-object]").count(), 0);
    assert.deepEqual(requests, ["GET", "GET", "GET"]);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "mobile world context overflow");
    assert.equal(new URL(page.url()).searchParams.get("section"), "settings");
    assert.equal(new URL(page.url()).searchParams.get("sourceTab"), "world");
    if (replay) {
      mode = "replay";
      await refresh.click();
      await panel.getByRole("heading", { name: `Geometria z map (${replay.maps.length})` }).waitFor();
      assert.equal(await panel.locator("[data-world-plane][data-projection-status=local]").count(), replay.calibrations.filter(row => row.projection_status === "local").length);
      assert.equal(await panel.locator("[data-world-object]").count(), replay.objects.length);
      console.log("M11 private API replay OK: stored evidence accepted without device access");
    }
    await page.getByRole("button", { name: "Dane pomiarowe", exact: true }).first().click();
    await page.getByRole("button", { name: "Katalog rewizji", exact: true }).click();
  } finally {
    unblockRefresh?.();
    await page.unroute(endpoint, handle);
  }
  console.log("M11 world context OK: local map and plane evidence, digest mismatch, temporal provenance, stale refresh, mobile, read-only request");
};
