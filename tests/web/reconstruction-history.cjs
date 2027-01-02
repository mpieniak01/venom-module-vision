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
    import {translate} from "./web-next/messages";
    const root=createRoot(document.getElementById("app"));
    const request=(path,init)=>window.mock(path,init?.method,init?.body&&JSON.parse(init.body));
    window.render=({context,room,measure=false})=>{
      const Component=measure?MeasurementCatalogue:ReconstructionHistory;
      root.render(<Component request={request} room={room} context={context} t={translate("pl")} lang="pl"
        onOpenMap={()=>{}} onOpenSession={()=>{}} onVisualVariantChanged={()=>window.changed()}/>);
    };
  `,resolveDir:root,loader:"tsx"},jsx:"automatic",nodePaths:[join(host,"node_modules")],
    bundle:true,write:false,outdir:"out",define:{"process.env.NODE_ENV":'"production"'}});
  const browser=await chromium.launch();
  try {
    const page=await browser.newPage();
    page.setDefaultTimeout(5000);
    const calls=[],errors=[];
    const room={building:"home",level:"first",room:"salon"};
    const scoped={building_id:"home",level_id:"first",room_id:"salon"};
    const baselineId="a".repeat(64),variantId="b".repeat(64),badId="c".repeat(64);
    const digest="d".repeat(64),group="e".repeat(64),groupSha="f".repeat(64);
    const map={map_id:"group",revision:"r1",sha256:digest};
    const context={room:scoped,context_revision:"rev",camera_profiles:[],source_refs:[],reference_layout:{quest_supplement:{
      operation_id:"root",group_model:{map_ref:map,group_id:group,group_sha256:groupSha,result_id:baselineId}}}};
    const sample={session_id:"root",label:"Capture",status:"finished",created_ms:1700000000000,updated_ms:1700000001000,...scoped,sources:[{source:"quest",status:"ready"}]};
    const attempt={session_id:"root",status:"finished",created_ms:sample.created_ms,updated_ms:sample.updated_ms,transfer_status:"committed",
      started_at:"2023-11-14T22:13:20Z",capture_id:"capture-"+"1".repeat(32),manifest_sha256:"2".repeat(64),modality_counts:{rgb:{verified:10,total:10}}};
    const result={operation_id:"root",session_id:"root",room:scoped,group_id:group,group_sha256:groupSha,map_ref:map,
      saved_ms:1700000001000,status:"pending",artifacts:[{kind:"glb",sha256:digest,size_bytes:48,available:true}],
      accepted_captures:[{capture_id:attempt.capture_id,manifest_sha256:attempt.manifest_sha256}],rejected_captures:[],texture:{area_fraction:.6}};
    let selection=null,changeCount=0;
    await page.exposeFunction("changed",()=>{changeCount++;});
    await page.exposeFunction("mock",async(path,method,body)=>{
      calls.push({path,method,body});
      if(path.includes("/reconstruction/history?")) return {schema_version:1,sessions:[sample],attempts:[attempt],
        results:[{...result,result_id:baselineId},{...result,result_id:variantId},{...result,result_id:badId,map_ref:{...map,sha256:"9".repeat(64)}}],
        total:3,limit:250,offset:0,damaged:0};
      if(path.includes("/rooms/visual-variant?")){
        if(method==="PUT") selection=body.selection;
        return {schema_version:1,status:selection?"selected":"baseline",selection};
      }
      if(path.endsWith("/scans/root")) return sample;
      throw Error("Unexpected request "+path);
    });
    page.on("pageerror",error=>errors.push(error.message));
    await page.setContent('<main id="app"></main>');
    for(const output of bundle.outputFiles) {
      if(output.path.endsWith(".js")) await page.addScriptTag({content:output.text});
      if(output.path.endsWith(".css")) await page.addStyleTag({content:output.text});
    }
    await page.evaluate(options=>window.render(options),{room,context});
    const row=id=>page.locator('[data-reconstruction-result="'+id+'"]');
    await row(baselineId).getByText(/Aktywny zapisany model/).waitFor();
    await row(variantId).getByText(/Identyczna zawartość SHA/).waitFor();
    await row(badId).getByRole("button").click();
    assert.equal(await page.locator("[data-visual-variant-select]").count(),0,"incompatible exact geometry cannot be selected");
    await row(variantId).getByRole("button").click();
    const choose=page.locator('[data-visual-variant-select="'+variantId+'"]');
    await choose.click();
    await page.locator('[data-visual-variant="selected"]').waitFor();
    assert.deepEqual(selection,{operation_id:"root",group_id:group,result_id:variantId,group_sha256:groupSha,map_ref:map,glb_sha256:digest});
    assert.equal(changeCount,1);
    await page.getByRole("button",{name:"Przywróć bazowy wariant wizualny"}).click();
    await page.locator('[data-visual-variant="baseline"]').waitFor();
    assert.equal(selection,null);
    assert.equal(changeCount,2);
    await page.getByLabel("Wykorzystanie w bieżącym modelu").selectOption("active");
    assert.equal(await page.locator("[data-reconstruction-result]").count(),1);
    await page.getByRole("button",{name:"Wróć do aktywnego modelu"}).click();
    assert.equal(await page.locator("[data-reconstruction-selected]").getAttribute("data-reconstruction-selected"),baselineId);
    await page.evaluate(options=>window.render(options),{room,context,measure:true});
    await page.locator('[data-scan-attempt-row="root"]').waitFor();
    assert.equal(calls.filter(call=>call.path.endsWith("/scans/root")).length,0,"lazy measurement details");
    await page.locator('[data-scan-attempt-row="root"]').getByRole("button",{name:"Dane z pomiaru"}).click();
    await page.locator('[data-catalogue-capture="root"]').waitFor();
    await page.getByRole("button",{name:"Otwórz sesję"}).waitFor();
    await page.getByLabel("Dane",{exact:true}).selectOption("depth");
    assert.equal(await page.locator("[data-scan-attempt-row]").count(),0);
    assert.deepEqual(errors,[]);
    console.log("Reconstruction history: immutable archive, scoped compatible visual variant and baseline restore, duplicate SHA, filters and lazy measurement detail OK");
  } finally {await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
