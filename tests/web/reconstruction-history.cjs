const {createRequire} = require("node:module");
const {resolve, join} = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const {chromium} = fromHost("playwright");
const {build} = fromHost("esbuild");
const root = resolve(__dirname, "../..");

async function run() {
  const bundle = await build({stdin:{contents:`
    import {createRoot} from "react-dom/client";
    import {ReconstructionHistory} from "./web-next/spatial-reconstruction-history";
    import {MeasurementCatalogue} from "./web-next/spatial-measurement-catalogue";
    import {ModelCaptureStatus,useVisualVariant} from "./web-next/spatial-model-status";
    import {translate} from "./web-next/messages";
    const root=createRoot(document.getElementById("app"));
    const request=(path,init)=>window.mock(path,init?.method,init?.body&&JSON.parse(init.body));
    function Model(props) {
      const variant=useVisualVariant(request,props.room,props.context,true,"pl",props.refreshEpoch);
      return <><ModelCaptureStatus {...props} onHistory={()=>{}}/><p data-model-variant>{variant.note}</p></>;
    }
    window.render=({context,room,measure=false,model=false,refreshEpoch=0})=>{
      const Component=model?Model:measure?MeasurementCatalogue:ReconstructionHistory;
      root.render(<Component request={request} room={room} context={context} t={translate("pl")} lang="pl"
        onOpenMap={()=>{}} onOpenSession={()=>{}} onVisualVariantChanged={()=>window.changed()} refreshEpoch={refreshEpoch}/>);
    };
  `,resolveDir:root,loader:"tsx"},jsx:"automatic",nodePaths:[join(host,"node_modules")],
    bundle:true,write:false,outdir:"out",define:{"process.env.NODE_ENV":'"production"'}});
  const browser=await chromium.launch();
  try {
    const browserContext=await browser.newContext();
    const page=await browserContext.newPage();
    page.setDefaultTimeout(5000);
    const calls=[],errors=[];
    const room={building:"home",level:"first",room:"salon"};
    const scoped={building_id:"home",level_id:"first",room_id:"salon"};
    const baselineId="a".repeat(64),variantId="b".repeat(64),badId="c".repeat(64);
    const digest="d".repeat(64),group="e".repeat(64),groupSha="f".repeat(64);
    const map={map_id:"group",revision:"r1",sha256:digest};
    const context={room:scoped,context_revision:"rev",camera_profiles:[],source_refs:[],reference_layout:{quest_supplement:{
      operation_id:"root",group_model:{map_ref:map,group_id:group,group_sha256:groupSha,result_id:baselineId}}}};
    const sample={session_id:"root",label:"Capture",status:"finished",created_ms:1700000000000,updated_ms:1700000001000,...scoped,sources:[
      {source:"quest",status:"ready",input_map:{map_id:"unpublished",revision:"r1",sha256:digest}},
      {source:"h40",status:"ready",input_map:map}]};
    const attempt={session_id:"root",status:"finished",created_ms:sample.created_ms,updated_ms:sample.updated_ms,transfer_status:"committed",
      started_at:"2023-11-14T22:13:20Z",capture_id:"capture-"+"1".repeat(32),manifest_sha256:"2".repeat(64),modality_counts:{rgb:{verified:10,total:10}}};
    const result={operation_id:"root",session_id:"root",room:scoped,group_id:group,group_sha256:groupSha,map_ref:map,
      saved_ms:1700000001000,status:"pending",artifacts:[{kind:"glb",sha256:digest,size_bytes:48,available:true}],
      accepted_captures:[{capture_id:attempt.capture_id,manifest_sha256:attempt.manifest_sha256}],rejected_captures:[],texture:{area_fraction:.6}};
    const active={...result,result_id:baselineId};
    let rows=[active,{...result,result_id:variantId},{...result,result_id:badId,map_ref:{...map,sha256:"9".repeat(64)}}];
    let selection=null,changeCount=0,rebuildResolve,variantFail=false;
    await page.exposeFunction("changed",()=>{changeCount++;});
    const mock=async(path,method,body)=>{
      calls.push({path,method,body});
      if(path.includes("/reconstruction/history?")) {
        const query=new URL(path,"http://test.local").searchParams, offset=Number(query.get("offset"));
        const scopedRows=query.get("scope")==="all" || query.get("room_id")==="salon" ? rows : [];
        const filtered=scopedRows.filter(row=>(!query.has("status") || row.status===query.get("status")) &&
          (!query.has("usage") || (row.result_id===baselineId)===(query.get("usage")==="active")) &&
          (!query.has("result_id") || row.result_id===query.get("result_id")) && (!query.has("operation_id") || row.operation_id===query.get("operation_id")))
          .sort((a,b)=>query.get("sort")==="oldest"?a.saved_ms-b.saved_ms:b.saved_ms-a.saved_ms);
        return {schema_version:1,sessions:[sample],attempts:[attempt],results:filtered.slice(offset,offset+250),
          total:filtered.length,limit:250,offset,damaged:0,statuses:[...new Set(scopedRows.map(row=>row.status))],
          active_result:query.get("active_result_id")===baselineId && scopedRows.includes(active)?active:null};
      }
      if(path.includes("/rooms/visual-variant?")){
        if(method==="PUT") selection=body.selection;
        if(variantFail && method!=="PUT") throw Error("temporary variant failure");
        return {schema_version:1,status:selection?"selected":"baseline",selection,model:selection?{...context.reference_layout.quest_supplement.group_model,...selection,colored_vertices:10}:null};
      }
      if(path.endsWith("/scans/root")) return sample;
      if(path.endsWith("/maps")) return {maps:[map]};
      if(path.endsWith("/build")) return new Promise(resolve=>{rebuildResolve=resolve;});
      throw Error("Unexpected request "+path);
    };
    await page.exposeFunction("mock",mock);
    page.on("pageerror",error=>errors.push(error.message));
    async function initialize(target){
      await target.route("http://test.local/",route=>route.fulfill({contentType:"text/html",body:'<main id="app"></main>'}));
      await target.goto("http://test.local/");
      for(const output of bundle.outputFiles) {
        if(output.path.endsWith(".js")) await target.addScriptTag({content:output.text});
        if(output.path.endsWith(".css")) await target.addStyleTag({content:output.text});
      }
    }
    await initialize(page);
    await page.evaluate(options=>window.render(options),{room,context});
    const row=id=>page.locator('[data-reconstruction-result="'+id+'"]');
    await row(baselineId).getByText(/Aktywny zapisany model/).waitFor();
    await row(variantId).getByText(/Identyczna zawartość SHA/).waitFor();
    await row(badId).getByRole("button").click();
    assert.equal(await page.locator("[data-visual-variant-select]").count(),0,"incompatible exact geometry cannot be selected");
    await row(variantId).getByRole("button").click();
    const choose=page.locator('[data-visual-variant-select="'+variantId+'"]');
    const second=await page.context().newPage();
    second.setDefaultTimeout(5000);
    second.on("pageerror",error=>errors.push(error.message));
    await second.exposeFunction("mock",mock);
    await second.exposeFunction("changed",()=>{});
    await initialize(second);
    variantFail=true;
    await second.evaluate(options=>window.render(options),{room,context,model:true});
    await second.locator("[data-model-variant]").getByText(/Nie udało się odczytać/).waitFor();
    variantFail=false;
    await second.evaluate(options=>window.render(options),{room,context,model:true,refreshEpoch:1});
    await second.waitForFunction(()=>document.querySelector("[data-model-variant]").textContent==="");
    await choose.click();
    await page.locator('[data-visual-variant="selected"]').waitFor();
    await second.locator("[data-model-variant]").getByText(/Wybrany wariant wizualny/).waitFor();
    assert.deepEqual(selection,{operation_id:"root",group_id:group,result_id:variantId,group_sha256:groupSha,map_ref:map,glb_sha256:digest});
    assert.equal(changeCount,1);
    await page.getByRole("button",{name:"Przywróć bazowy wariant wizualny"}).click();
    await page.locator('[data-visual-variant="baseline"]').waitFor();
    await second.waitForFunction(()=>document.querySelector("[data-model-variant]").textContent==="");
    assert.equal(selection,null);
    assert.equal(changeCount,2);
    await page.getByLabel("Wykorzystanie w bieżącym modelu").selectOption("active");
    await page.waitForFunction(()=>document.querySelectorAll("[data-reconstruction-result]").length===1);
    await page.getByRole("button",{name:"Wróć do aktywnego modelu"}).click();
    assert.equal(await page.locator("[data-reconstruction-selected]").getAttribute("data-reconstruction-selected"),baselineId);
    rows=[active,...Array.from({length:251},(_,index)=>({...result,result_id:(index+1000).toString(16).padStart(64,"0"),saved_ms:result.saved_ms+index+1,status:index===0?"unavailable":"pending"}))];
    await page.getByRole("button",{name:"Odśwież"}).click();
    await page.getByRole("button",{name:"Następna strona"}).waitFor();
    assert.equal(await row(baselineId).count(),0,"active baseline is beyond the first page");
    await page.locator("select").filter({has:page.locator('option[value="oldest"]')}).selectOption("oldest");
    await row(baselineId).waitFor();
    await page.locator("select").filter({has:page.locator('option[value="newest"]')}).selectOption("newest");
    await row(baselineId).waitFor({state:"detached"});
    await second.evaluate(options=>window.render(options),{room,context,model:true,refreshEpoch:2});
    await second.locator("[data-model-capture-status]").getByText("Wykorzystane w modelu: 1").waitFor();
    await page.getByRole("button",{name:"Wróć do aktywnego modelu"}).click();
    await page.locator(`[data-reconstruction-selected="${baselineId}"]`).waitFor();
    assert.ok(calls.some(call=>{const query=new URL(call.path,"http://test.local").searchParams;return query.get("result_id")===baselineId&&query.get("operation_id")==="root";}),"exact result lookup beyond page");
    await page.getByLabel("Stan zapisu").selectOption("unavailable");
    await page.waitForFunction(()=>document.querySelectorAll("[data-reconstruction-result]").length===1);
    await page.getByLabel("Stan zapisu").selectOption("pending");
    await page.getByRole("button",{name:"Przelicz z zapisanych danych"}).click();
    await page.waitForFunction(()=>[...document.querySelectorAll("button")].some(button=>button.disabled&&button.textContent.includes("Przelicz")));
    const built={...result,result_id:badId,status:"unavailable",saved_ms:result.saved_ms+10000};
    rows=[...rows,built];
    rebuildResolve({result_id:badId});
    await page.locator(`[data-reconstruction-selected="${badId}"]`).waitFor();
    assert.equal(await row(badId).count(),0,"rebuilt exact result is shown outside the filtered list");
    rows=rows.filter(row=>row!==built);
    await page.getByLabel("Stan zapisu").selectOption("");
    await page.getByRole("button",{name:"Następna strona"}).click();
    await page.waitForFunction(()=>document.querySelectorAll("[data-reconstruction-result]").length===2);
    await page.getByRole("button",{name:"Przelicz z zapisanych danych"}).click();
    await page.waitForFunction(()=>[...document.querySelectorAll("button")].some(button=>button.disabled&&button.textContent.includes("Przelicz")));
    const nextRoom={...room,room:"office"};
    await page.evaluate(options=>window.render(options),{room:nextRoom,context:null});
    await page.waitForFunction(()=>document.querySelectorAll("[data-reconstruction-result]").length===0);
    assert.ok(calls.some(call=>call.path.includes("room_id=office")&&call.path.includes("offset=0")),"new scoped room starts at page zero");
    rebuildResolve?.({result_id:badId});
    await page.evaluate(options=>window.render(options),{room,context});
    await page.getByRole("button",{name:"Następna strona"}).waitFor();
    assert.notEqual(await page.locator("[data-reconstruction-selected]").getAttribute("data-reconstruction-selected"),badId,"old rebuild cannot select a result in the new scope");
    await page.evaluate(options=>window.render(options),{room,context,measure:true});
    await page.locator('[data-scan-attempt-row="root"]').waitFor();
    await page.locator('[data-scan-attempt-row="root"]').getByText(/Wykorzystane/).waitFor();
    assert.equal(calls.filter(call=>call.path.endsWith("/scans/root")).length,0,"lazy measurement details");
    await page.locator('[data-scan-attempt-row="root"]').getByRole("button",{name:"Dane z pomiaru"}).click();
    await page.locator('[data-catalogue-capture="root"]').waitFor();
    await page.getByRole("button",{name:"Otwórz sesję"}).waitFor();
    await page.locator("[data-input-map-provenance]").getByText(/unpublished/).waitFor();
    await page.getByRole("button",{name:/Pokaż zapisaną mapę · r1/}).waitFor();
    await page.getByLabel("Dane",{exact:true}).selectOption("depth");
    assert.equal(await page.locator("[data-scan-attempt-row]").count(),0);
    const invalidContext=structuredClone(context);
    invalidContext.reference_layout.quest_supplement.group_model.group_id="invalid";
    const beforeInvalid=calls.length;
    await page.evaluate(options=>window.render(options),{room,context:invalidContext,model:true});
    await page.locator("[data-model-capture-status]").getByText("Wykorzystane w modelu: —").waitFor();
    assert.ok(calls.slice(beforeInvalid).some(call=>call.path.includes("/reconstruction/history?")&&!call.path.includes("active_")),"malformed active identity is omitted from the query");
    assert.deepEqual(errors,[]);
    console.log("Reconstruction history: immutable archive, scoped compatible visual variant and baseline restore, duplicate SHA, filters and lazy measurement detail OK");
  } finally {await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
