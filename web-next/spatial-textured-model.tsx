"use client";

import { useEffect, useRef, useState } from "react";
import type { Object3D, Texture } from "three";
import type { Translate } from "./messages";
import styles from "./spatial-textured-model.module.css";

export type ModelTransform = { rotation: number[][]; translation_m: number[] };
type View = "inside" | "overview";

function disposeModel(model: Object3D) {
  const geometries = new Set<{ dispose(): void }>();
  const materials = new Set<{ dispose(): void }>();
  const textures = new Set<Texture>();
  model.traverse(object => {
    if (!("isMesh" in object && object.isMesh) && !("isPoints" in object && object.isPoints) &&
        !("isLine" in object && object.isLine)) return;
    const renderable = object as import("three").Mesh | import("three").Points | import("three").Line;
    geometries.add(renderable.geometry);
    for (const material of Array.isArray(renderable.material) ? renderable.material : [renderable.material]) {
      materials.add(material);
      for (const value of Object.values(material)) {
        if (value?.isTexture) textures.add(value);
      }
    }
  });
  for (const texture of textures) {
    const image = texture.source.data;
    if (typeof ImageBitmap !== "undefined" && image instanceof ImageBitmap) image.close();
    texture.dispose();
  }
  for (const resource of [...geometries, ...materials]) resource.dispose();
}

export function TexturedRoomModel({ url, t, transform, interiorPoint, embedded = false }: Readonly<{
  url: string;
  t: Translate;
  transform?: ModelTransform;
  interiorPoint?: readonly [number, number];
  embedded?: boolean;
}>) {
  const host = useRef<HTMLDivElement>(null);
  const setView = useRef<(view: View) => void>(() => undefined);
  const [view, setActiveView] = useState<View>("inside");
  const [insideAvailable, setInsideAvailable] = useState(true);
  const [open, setOpen] = useState(embedded);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [attempt, setAttempt] = useState(0);
  const transformKey = JSON.stringify(transform ?? null);
  const interiorKey = JSON.stringify(interiorPoint ?? null);

  useEffect(() => {
    if (!open || !host.current) return;
    const container = host.current;
    const controller = new AbortController();
    let cleanup = () => {};
    setState("loading");

    async function load() {
      const location = new URL(url, window.location.origin);
      if (location.origin !== window.location.origin) throw new Error("external_model");
      const [THREE, { GLTFLoader }, { OrbitControls }, response] = await Promise.all([
        import("three"),
        import("three/addons/loaders/GLTFLoader.js"),
        import("three/addons/controls/OrbitControls.js"),
        fetch(location, { signal: controller.signal, credentials: "same-origin", redirect: "error" }),
      ]);
      if (!response.ok) throw new Error("model_fetch");
      const bytes = await response.arrayBuffer();
      if (controller.signal.aborted) return;

      const manager = new THREE.LoadingManager();
      manager.setURLModifier(resource => {
        if (!resource.startsWith("blob:") && !resource.startsWith("data:")) throw new Error("external_model_resource");
        return resource;
      });
      const model = (await new GLTFLoader(manager).parseAsync(bytes, "")).scene;
      if (controller.signal.aborted) { disposeModel(model); return; }
      cleanup = () => disposeModel(model);

      const alignment: ModelTransform | null = JSON.parse(transformKey);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color("#111e2c");
      const frame = new THREE.Group();
      if (alignment) {
        const [r, s, q] = alignment.rotation;
        const [x, y, z] = alignment.translation_m;
        const values = [...r, ...s, ...q, x, y, z];
        if (values.length !== 12 || !values.every(Number.isFinite)) throw new Error("model_transform");
        frame.matrix.set(r[0], r[1], r[2], x, s[0], s[1], s[2], y, q[0], q[1], q[2], z, 0, 0, 0, 1);
        frame.matrixAutoUpdate = false;
      }
      frame.add(model);
      scene.add(frame);
      scene.updateMatrixWorld(true);
      const bounds = new THREE.Box3().setFromObject(frame);
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const span = Math.max(size.x, size.y, size.z);
      if (bounds.isEmpty() || !Number.isFinite(span) || span <= 0) throw new Error("model_bounds");
      const canInspectInside = Math.min(size.x, size.y, size.z) > Math.max(0.02, span * 0.02);
      setInsideAvailable(canInspectInside);

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.setClearColor(scene.background);
      renderer.domElement.tabIndex = 0;
      renderer.domElement.setAttribute("aria-label", container.getAttribute("aria-label") ?? "3D");
      container.appendChild(renderer.domElement);
      cleanup = () => {
        renderer.dispose(); renderer.domElement.remove(); disposeModel(model);
      };

      const camera = new THREE.PerspectiveCamera(65, 1, Math.max(0.01, span / 1000), span * 30);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 2.2));
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = false;
      controls.minDistance = span * 0.015;
      controls.maxDistance = span * 6;
      const draw = () => renderer.render(scene, camera);
      function resize() {
        const width = Math.max(1, container.clientWidth);
        const height = Math.max(1, container.clientHeight);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        renderer.setSize(width, height, false);
        draw();
      }
      let mode: View = "inside";
      let yaw = -Math.PI / 4;
      let pitch = -0.05;
      let drag: { id: number; x: number; y: number } | undefined;
      const canvas = renderer.domElement;
      const point: [number, number] | null = JSON.parse(interiorKey);
      const interior = point && point.every(Number.isFinite) &&
        point[0] > bounds.min.x && point[0] < bounds.max.x &&
        point[1] > bounds.min.z && point[1] < bounds.max.z ? point : [center.x, center.z];
      function look(dx: number, dy: number) {
        yaw -= dx;
        pitch = THREE.MathUtils.clamp(pitch - dy, -Math.PI / 2 + 0.02, Math.PI / 2 - 0.02);
        camera.rotation.set(pitch, yaw, 0, "YXZ");
        draw();
      }
      function pointerDown(event: PointerEvent) {
        if (mode !== "inside" || event.button !== 0 || drag) return;
        canvas.focus({preventScroll: true});
        canvas.setPointerCapture(event.pointerId);
        drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
      }
      function pointerMove(event: PointerEvent) {
        if (mode !== "inside" || drag?.id !== event.pointerId) return;
        look((event.clientX - drag.x) * 0.005, (event.clientY - drag.y) * 0.005);
        drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
      }
      function pointerEnd(event: PointerEvent) {
        if (drag?.id === event.pointerId) drag = undefined;
      }
      function wheel(event: WheelEvent) {
        if (mode !== "inside") return;
        event.preventDefault();
        camera.fov = THREE.MathUtils.clamp(camera.fov + Math.sign(event.deltaY) * 4, 30, 100);
        camera.updateProjectionMatrix();
        draw();
      }
      function keyDown(event: KeyboardEvent) {
        if (mode !== "inside") return;
        const directions: Record<string, [number, number]> = {ArrowLeft: [-0.08,0], ArrowRight: [0.08,0], ArrowUp: [0,-0.08], ArrowDown: [0,0.08]};
        const direction = Object.hasOwn(directions, event.key) ? directions[event.key] : undefined;
        if (!direction) return;
        event.preventDefault();
        look(...direction);
      }
      canvas.addEventListener("pointerdown", pointerDown);
      canvas.addEventListener("pointermove", pointerMove);
      canvas.addEventListener("pointerup", pointerEnd);
      canvas.addEventListener("pointercancel", pointerEnd);
      canvas.addEventListener("lostpointercapture", pointerEnd);
      canvas.addEventListener("wheel", wheel, {passive: false});
      canvas.addEventListener("keydown", keyDown);
      setView.current = requestedView => {
        const view = requestedView === "inside" && !canInspectInside ? "overview" : requestedView;
        mode = view;
        setActiveView(view);
        drag = undefined;
        controls.enabled = view === "overview";
        camera.fov = 65;
        camera.updateProjectionMatrix();
        if (view === "inside") {
          renderer.clippingPlanes = [];
          const eye = bounds.min.y + Math.min(1.55, size.y * 0.62);
          camera.position.set(interior[0], eye, interior[1]);
          yaw = -Math.PI / 4;
          pitch = -0.05;
          look(0,0);
        } else {
          // A horizontal section reveals the interior while the full mesh remains in the GLB.
          renderer.clippingPlanes = canInspectInside ? [new THREE.Plane(new THREE.Vector3(0, -1, 0), bounds.min.y + size.y * 0.72)] : [];
          camera.position.copy(center).add(new THREE.Vector3(span * 0.59, span * 0.56, span * 0.70));
          controls.target.copy(center);
          controls.update();
          draw();
        }
      };
      controls.addEventListener("change", draw);
      const observer = new ResizeObserver(resize);
      observer.observe(container);
      function contextLost(event: Event) {
        event.preventDefault();
        setState("error");
      }
      renderer.domElement.addEventListener("webglcontextlost", contextLost);
      cleanup = () => {
        observer.disconnect();
        controls.removeEventListener("change", draw);
        renderer.domElement.removeEventListener("webglcontextlost", contextLost);
        canvas.removeEventListener("pointerdown", pointerDown);
        canvas.removeEventListener("pointermove", pointerMove);
        canvas.removeEventListener("pointerup", pointerEnd);
        canvas.removeEventListener("pointercancel", pointerEnd);
        canvas.removeEventListener("lostpointercapture", pointerEnd);
        canvas.removeEventListener("wheel", wheel);
        canvas.removeEventListener("keydown", keyDown);
        controls.dispose();
        renderer.dispose();
        renderer.domElement.remove();
        disposeModel(model);
        setView.current = () => undefined;
      };
      resize();
      setView.current("inside");
      setState("ready");
    }

    void load().catch(() => {
      if (!controller.signal.aborted) { cleanup(); cleanup = () => {}; setState("error"); }
    });
    return () => { controller.abort(); cleanup(); };
  }, [open, url, transformKey, interiorKey, attempt]);

  return <section className={styles.model} data-textured-model={open ? state : "closed"}>
    <div className={styles.actions}>
      {!embedded && <button aria-expanded={open} onClick={() => setOpen(value => !value)}>{t(open ? "textureModelClose" : "textureModelOpen")}</button>}
      <a href={url} download>{t("scanArtifactDownload")} GLB</a>
    </div>
    {open && <>
      <div className={styles.viewport} aria-label={t(insideAvailable ? "textureModelInside" : "textureModelOverview")} ref={host}/>
      {state === "loading" && <p role="status">{t("loading")}</p>}
      {state === "error" && <p role="alert">{t("textureModelError")} <button onClick={() => setAttempt(value => value + 1)}>{t("retry")}</button></p>}
      {state === "ready" && <>
        <div className={styles.actions}>
          <button disabled={!insideAvailable} aria-pressed={view === "inside"} onClick={() => setView.current("inside")}>{t("textureModelInside")}</button>
          <button aria-pressed={view === "overview"} onClick={() => setView.current("overview")}>{t(insideAvailable ? "textureModelSection" : "textureModelOverview")}</button>
        </div>
        <p>{t(view === "inside" ? "textureModelInsideControls" : "textureModelControls")}</p>
      </>}
    </>}
  </section>;
}
