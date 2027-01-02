const {createRequire} = require("node:module");
const {resolve, join} = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const {chromium} = fromHost("playwright");
const {build} = fromHost("esbuild");
const root = resolve(__dirname, "../..");

async function run() {
  const bundle = await build({stdin: {contents: `
    import {createRoot} from "react-dom/client";
    import {useState} from "react";
    import {useRoomContext} from "./web-next/room-context";
    const request = (path, init) => window.mock(path, init?.method);
    function App() {
      const [room, setRoom] = useState("a");
      const [occupancy, setOccupancy] = useState(false);
      const [active, setActive] = useState(true);
      const state = useRoomContext(request, {building:"home",level:"first",room},active,occupancy);
      return <><button onClick={()=>setRoom("b")}>B</button><button onClick={()=>setRoom("a")}>A</button>
        <button onClick={()=>setOccupancy(true)}>Grid</button><button onClick={()=>setOccupancy(false)}>Hide grid</button>
        <button onClick={()=>setActive(!active)}>Toggle</button><button onClick={()=>state.refreshContext()}>Refresh</button>
        <button onClick={()=>void state.request("/api/vision/v1/room-map-bindings",{method:"PUT"})}>Bind</button>
        <button onClick={()=>void state.request("/api/vision/v1/room-calibration/sessions/s/measurements",{method:"PATCH"})}>Draft</button>
        <output id="context">{state.context?.context_revision ?? (state.failed ? "failed" : "none")}</output>
        <output id="grid">{state.occupancy?.context_revision ?? (state.occupancyFailed ? "failed" : "none")}</output></>;
    }
    createRoot(document.getElementById("app")).render(<App/>);
  `, resolveDir:root, loader:"tsx"}, jsx:"automatic", nodePaths:[join(host,"node_modules")], bundle:true, write:false,
    define:{"process.env.NODE_ENV":'"production"'}});
  const browser = await chromium.launch();
  try {
    const browserContext = await browser.newContext();
    await browserContext.route("http://fixture/", route => route.fulfill({contentType:"text/html",body:'<div id="app"></div>'}));
    const page = await browserContext.newPage();
    const calls = [];
    let revision = 1;
    let releaseA;
    let pendingA = true;
    let failGrid = false;
    let releaseRefresh;
    let waitRefresh = false;
    const mock = async (path, method) => {
      const url = new URL(path,"http://fixture");
      const room = url.searchParams.get("room_id");
      calls.push({path:url.pathname, room, method});
      if (url.pathname.endsWith("/context")) {
        const result = {context_revision:`${room}${revision}`, room:{building_id:"home",level_id:"first",room_id:room}};
        if (waitRefresh) {
          waitRefresh = false;
          await new Promise(resolve => { releaseRefresh = resolve; });
        }
        if (room === "a" && pendingA) {
          pendingA = false;
          await new Promise(resolve => {releaseA = resolve;});
        }
        return result;
      }
      if (url.pathname.endsWith("/occupancy")) {
        if (failGrid) {failGrid = false; throw Error("fixture failure");}
        return {context_revision:url.searchParams.get("context_revision"),grid:null};
      }
      if (url.pathname.endsWith("/room-map-bindings")) revision++;
      return {};
    };
    await page.exposeFunction("mock", mock);
    await page.goto("http://fixture/");
    await page.addScriptTag({content:bundle.outputFiles[0].text});
    await page.waitForFunction(()=>document.querySelector("#context")?.textContent === "none");
    for (let attempt=0; !releaseA && attempt<100; attempt++) await new Promise(resolve=>setTimeout(resolve,10));
    assert.ok(releaseA,"initial request started");
    await page.getByRole("button",{name:"B",exact:true}).click();
    await page.waitForFunction(()=>document.querySelector("#context").textContent === "b1");
    releaseA();
    await page.waitForTimeout(100);
    assert.equal(await page.locator("#context").textContent(),"b1");
    assert.equal(calls.filter(call=>call.path.endsWith("/occupancy")).length,0);
    await page.getByRole("button",{name:"Grid",exact:true}).click();
    await page.waitForFunction(()=>document.querySelector("#grid").textContent === "b1");
    const count = calls.length;
    await page.getByRole("button",{name:"Hide grid"}).click();
    await page.getByRole("button",{name:"Grid",exact:true}).click();
    await page.waitForTimeout(150);
    assert.equal(calls.length,count,"unchanged revision is reused without polling");
    await page.getByRole("button",{name:"Draft"}).click();
    await page.waitForTimeout(100);
    assert.equal(calls.length,count+1,"draft measurements do not invalidate published room geometry");
    await page.getByRole("button",{name:"Bind"}).click();
    await page.waitForFunction(()=>document.querySelector("#grid").textContent === "b2");
    assert.equal(await page.locator("#context").textContent(),"b2");
    failGrid = true;
    await page.getByRole("button",{name:"A",exact:true}).click();
    await page.waitForFunction(()=>document.querySelector("#grid").textContent === "failed");
    await page.getByRole("button",{name:"Refresh"}).click();
    await page.waitForFunction(()=>document.querySelector("#grid").textContent === "a2");
    assert.equal(await page.locator("#context").textContent(),"a2");
    waitRefresh = true;
    await page.getByRole("button", {name:"Refresh"}).click();
    for (let attempt=0; !releaseRefresh && attempt<100; attempt++) await new Promise(resolve=>setTimeout(resolve,10));
    assert.ok(releaseRefresh,"refresh started");
    assert.equal(await page.locator("#context").textContent(),"a2","last ready model remains visible during refresh");
    assert.equal(await page.locator("#grid").textContent(),"a2","last ready grid remains visible during refresh");
    releaseRefresh();
    const second = await browserContext.newPage();
    await second.exposeFunction("mock", mock);
    await second.goto("http://fixture/");
    await second.addScriptTag({content:bundle.outputFiles[0].text});
    await second.waitForFunction(()=>document.querySelector("#context").textContent === "a2");
    await second.getByRole("button",{name:"Bind"}).click();
    await page.waitForFunction(()=>document.querySelector("#grid").textContent === "a3");
    await second.waitForFunction(()=>document.querySelector("#context").textContent === "a3");
    await second.close();
    console.log("Room context: exact room, lazy occupancy, stale response, mutation invalidation, cross-tab broadcast and retry OK");
  } finally {await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
