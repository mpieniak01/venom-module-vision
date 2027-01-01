/* Synthetic operator-only tests; no physical sources or live network. */
const assert = require("node:assert/strict");
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

function roomFixture() {
  const frame={id:"local",unit:"m",handedness:"right",axes:["right","up","back"]};
  const ref={map_id:"room",revision:"r1",sha256:"d".repeat(64)};
  const layer={kind:"polygon",layer_id:"floor",source_id:"quest",source_revision:"s1",frame_id:frame.id,
    status:"pending",vertices:[[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2]]};
  const document={map_id:ref.map_id,revision:ref.revision,status:"pending",schema_version:1,frame,
    sources:[{source_id:"quest",revision:"s1"}],layers:[layer]};
  const objects=["Krzesło niebieskie","Krzesło przy drzwiach","Stół","Laptop","Lampa"].map((display_name,i)=>({
    object_id:"obj-"+i,display_id:"OBJ-"+i,display_name,category_id:["chair","chair","table","computer","lamp"][i],
    aliases:[],room_id:"simulation",state:"active",revision:i===0?4:1,
    current_placement:{map:ref,frame_id:frame.id,unit:frame.unit,axes:frame.axes,
      geometry:{kind:"point",point:[i%3-1,0,Math.floor(i/3)-0.5]}},
  }));
  return {map:{document,sha256:ref.sha256},objects};
}

async function checkReopenedRoom(page,bundle,room) {
  const {map_id,revision}=room.map.document;
  await page.setViewportSize({width:1440,height:960});
  await page.goto("http://127.0.0.1:12345/vision?"+new URLSearchParams({map:map_id,revision}));
  await page.evaluate(data=>{
    window.room=data;
    window.labels=[];
    const draw=CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText=function(...args){
      if(this.canvas.closest("[data-object-workspace]"))window.labels.push(args[0]);
      return draw.apply(this,args);
    };
  },room);
  for(const file of bundle.outputFiles) {
    if(file.path.endsWith(".css"))await page.addStyleTag({content:file.text});
    else await page.addScriptTag({content:file.text});
  }
  const workspace=page.locator("[data-object-workspace]");
  await workspace.locator("canvas").waitFor();
  for(const name of ["Widok 2D","Widok 3D","Widok 2D"]){
    const button=workspace.getByRole("button",{name,exact:true});
    if(await button.getAttribute("aria-pressed")!=="true"){
      await page.evaluate(()=>window.labels=[]);
      await button.click();
    }
    assert.equal(await button.getAttribute("aria-pressed"),"true");
    await page.waitForFunction(()=>window.room.objects.every(row=>window.labels.includes(row.display_name)));
    assert.equal(await workspace.locator("[data-catalog-object]").count(),5);
    for(const row of room.objects){
      const item=workspace.locator('[data-catalog-object="'+row.object_id+'"]');
      assert.equal(await item.locator("strong").innerText(),row.display_name);
      assert((await item.locator("small").innerText()).includes(row.display_id));
    }
  }
  assert(await page.evaluate(()=>window.calls.every(call=>call.method==="GET")));
}

async function checkSuggestions(page) {
  const workspace=page.locator("[data-object-workspace]");
  const review=workspace.locator("[data-object-suggestion-review]");
  const show=review.getByRole("button",{name:"Pokaż kandydatów"});
  await workspace.locator("[data-catalog-object=obj-0]").click();
  await review.getByText("Ręczne potwierdzenie",{exact:false}).waitFor();
  assert.match(await review.innerText(),/Wersja przy potwierdzeniu r3.*Aktualna wersja obiektu r4/);
  assert.match(await review.innerText(),/tożsamość i położenie pozostają nieustalone/);
  assert.equal(await page.evaluate(()=>window.calls.filter(call=>call.path==="/objects/suggestions").length),0);
  await show.click();
  await review.locator("[data-suggestion-object=obj-1]").waitFor();
  const first=await page.evaluate(()=>window.calls.find(call=>call.path==="/objects/suggestions"));
  assert.deepEqual(first.params,{observation_id:"e".repeat(64),decision_id:"f".repeat(64)});
  await review.getByRole("button",{name:"Odrzuć lokalnie Krzesło przy drzwiach"}).click();
  assert.equal(await review.locator("[data-suggestion-object=obj-1]").count(),0);
  await review.getByRole("button",{name:"Więcej",exact:true}).click();
  await review.locator("[data-suggestion-object=obj-2]").waitFor();
  assert.equal(await review.locator("[data-suggestion-object=obj-1]").count(),0,"dismissal survives paging");
  assert(await page.evaluate(()=>window.calls.every(call=>call.method==="GET")),"suggestions and local dismissal are read-only");

  // A noncooperative transport resolves the old request even after it was aborted.
  await page.evaluate(()=>window.delaySuggestions=true);
  await show.click();
  await page.waitForFunction(()=>window.releaseSuggestions);
  await workspace.locator("[data-catalog-object=obj-1]").click();
  await page.waitForFunction(()=>window.suggestionSignal.aborted);
  await page.evaluate(()=>{window.delaySuggestions=false;window.releaseSuggestions();window.releaseSuggestions=null;});
  assert.equal(await review.count(),0,"old observation result must disappear on object change");
  await page.evaluate(()=>window.supersededObservation=true);
  await workspace.locator("[data-catalog-object=obj-0]").click();
  await workspace.getByText("Historia obserwacji",{exact:true}).click();
  await workspace.getByText("decyzja historyczna",{exact:false}).waitFor();
  assert.equal(await review.count(),0,"superseded confirmation must not generate suggestions");
  assert.equal(await workspace.getByRole("button",{name:"Odłącz obserwację"}).count(),0);
  await workspace.locator("[data-catalog-object=obj-1]").click();
  await page.evaluate(()=>window.supersededObservation=false);
  await workspace.locator("[data-catalog-object=obj-0]").click();
  await show.waitFor();
  assert.equal(await review.locator("[data-suggestion-object]").count(),0);

  // Reselecting the active object refreshes a decision changed by another client.
  await page.evaluate(()=>window.supersededObservation=true);
  await workspace.locator("[data-catalog-object=obj-0]").click();
  await workspace.getByText("Historia obserwacji",{exact:true}).click();
  await workspace.getByText("decyzja historyczna",{exact:false}).waitFor();
  assert.equal(await review.count(),0);
  await page.evaluate(()=>window.supersededObservation=false);
  await workspace.locator("[data-catalog-object=obj-0]").click();
  await show.waitFor();

  // Verify the exact confirmation returned by the service.
  await page.evaluate(()=>window.badSuggestionDecision=true);
  await show.click();
  await review.getByRole("alert").waitFor();
  assert.equal(await review.locator("[data-suggestion-object]").count(),0);
  await page.evaluate(()=>{window.badSuggestionDecision=false;window.badSuggestionRevision=true;});
  await show.click();
  await review.getByRole("alert").waitFor();
  assert.equal(await review.locator("[data-suggestion-object]").count(),0);
  await page.evaluate(()=>{window.badSuggestionRevision=false;window.badCandidateRevision=true;});
  await show.click();
  await review.getByRole("alert").waitFor();
  assert.equal(await review.locator("[data-suggestion-object]").count(),0);
  await page.evaluate(()=>{window.badCandidateRevision=false;window.bumpObject("obj-1");});
  await show.click();
  await review.locator("[data-suggestion-object=obj-1]").waitFor();
  assert.match(await review.locator("[data-suggestion-object=obj-1]").innerText(),/r2/);
  assert(await page.evaluate(()=>window.calls.some(call=>call.path==="/objects/obj-1"&&call.method==="GET")));
  await page.evaluate(()=>{window.delaySuggestions=true;});
  await show.click();
  await page.waitForFunction(()=>window.releaseSuggestions);
  await workspace.getByLabel("Nazwa obiektu").fill("Krzesło po edycji");
  await workspace.getByRole("button",{name:"Zapisz obiekt",exact:true}).first().click();
  await page.waitForFunction(()=>window.suggestionSignal.aborted);
  await page.evaluate(()=>{window.delaySuggestions=false;window.releaseSuggestions();window.releaseSuggestions=null;});
  await review.getByText("Aktualna wersja obiektu r5",{exact:false}).waitFor();
  assert.equal(await review.locator("[data-suggestion-object]").count(),0,"old revision data must not render");
  await show.click();
  await review.locator("[data-suggestion-object=obj-1]").waitFor();

  await page.evaluate(()=>window.delaySuggestions=true);
  await show.click();
  await page.waitForFunction(()=>window.releaseSuggestions);
  page.once("dialog",dialog=>dialog.accept());
  await workspace.getByRole("button",{name:"Odłącz obserwację"}).click();
  await page.waitForFunction(()=>window.suggestionSignal.aborted);
  await page.evaluate(()=>{window.delaySuggestions=false;window.releaseSuggestions();window.releaseSuggestions=null;});
  await review.waitFor({state:"detached"});
  assert.deepEqual(await page.evaluate(()=>window.calls.filter(call=>call.method!=="GET").map(call=>call.path)),["/objects/obj-0","/observations/"+"e".repeat(64)+"/revoke"]);
}

async function checkOc18(page) {
  const workspace=page.locator("[data-object-workspace]");
  const sidebar=workspace.locator("aside").first();
  const details=workspace.locator("aside").last();
  const rows=sidebar.locator("[data-catalog-object]");
  const category=sidebar.getByLabel("Kategoria");
  await page.evaluate(()=>window.catalogPageSize=2);
  await category.selectOption("chair");
  await sidebar.locator("[data-catalog-object=obj-1]").waitFor();
  assert.equal(await rows.count(),2);
  assert(await page.evaluate(()=>window.calls.some(call=>call.path==="/objects"&&call.params.category_id==="chair"&&call.params.state==="active")));
  await category.selectOption("");
  await sidebar.locator("[data-catalog-object=obj-4]").waitFor();
  await sidebar.getByLabel("Archiwalny",{exact:true}).check();
  await sidebar.getByRole("button",{name:"Więcej",exact:true}).waitFor();
  const search=sidebar.getByRole("searchbox");
  await search.fill("Laptop");
  await sidebar.getByText("Brak pasujących obiektów na wczytanych stronach.").waitFor();
  await sidebar.getByRole("button",{name:"Więcej",exact:true}).click();
  await sidebar.locator("[data-catalog-object=obj-3]").waitFor();
  assert(await page.evaluate(()=>window.calls.some(call=>call.path==="/objects"&&call.params.cursor==="obj-1"&&!call.params.state)));
  await search.fill("");
  assert.equal(await rows.count(),4);
  await sidebar.getByRole("combobox",{name:/^Pomieszczenie/}).selectOption("simulation");
  await sidebar.getByRole("button",{name:"Więcej",exact:true}).waitFor();
  assert(await page.evaluate(()=>window.calls.some(call=>call.path==="/objects"&&call.params.room_id==="simulation")));
  await page.evaluate(()=>window.failCatalog=true);
  await category.selectOption("chair");
  await sidebar.getByText("Katalog chwilowo niedostępny.").waitFor();
  await page.evaluate(()=>window.failCatalog=false);
  await sidebar.getByRole("button",{name:"Ponów",exact:true}).click();
  await sidebar.locator("[data-catalog-object=obj-1]").waitFor();

  await category.selectOption("");
  await page.evaluate(()=>{window.failHistory=true;window.failObservations=true;window.historyPageSize=1;
    const event=(object,revision)=>({revision,action:"patch",created_ms:123,object,reason:"Powód "+revision});
    window.historyPages={"obj-0":[event(window.room.objects[0],1),event(window.room.objects[0],2)],"obj-1":[event(window.room.objects[1],1)]};
  });
  await sidebar.locator("[data-catalog-object=obj-0]").click();
  await details.getByText("Historia obserwacji niedostępna.").waitFor();
  const history=details.locator("details").filter({has:page.locator("summary",{hasText:/^Historia$/})});
  await history.locator("summary").click();
  await history.getByText("Historia zmian niedostępna.").waitFor();
  await page.evaluate(()=>{window.failHistory=false;window.failObservations=false;});
  await history.getByRole("button",{name:"Ponów",exact:true}).click();
  await history.getByText("Powód 1",{exact:false}).waitFor();
  await history.getByRole("button",{name:"Więcej",exact:true}).click();
  await history.getByText("Powód 2",{exact:false}).waitFor();
  await sidebar.locator("[data-catalog-object=obj-1]").click();
  await history.getByText("Krzesło przy drzwiach",{exact:false}).waitFor();
  assert(!await history.getByText("Powód 2",{exact:false}).isVisible(),"history from previous object must not persist");
  assert.equal(await history.getByRole("button",{name:"Więcej",exact:true}).count(),0);

  await details.getByLabel("Nazwa obiektu").fill("Lokalny szkic");
  await page.evaluate(()=>{window.conflict=true;
    window.concurrentRecord={...window.room.objects[1],revision:2,aliases:["Nowy alias"]};
  });
  await workspace.getByRole("button",{name:"Zapisz obiekt",exact:true}).first().click();
  await workspace.getByText("Inna edycja zmieniła rekord.",{exact:false}).waitFor();
  await page.evaluate(()=>window.conflict=false);
  await workspace.getByRole("button",{name:"Wczytaj aktualną rewizję i zachowaj formularz",exact:true}).click();
  await page.waitForFunction(()=>window.concurrentRecord===null);
  assert.equal(await details.getByLabel("Nazwa obiektu").inputValue(),"Lokalny szkic");
  assert.equal(await details.getByLabel("Inne nazwy",{exact:false}).inputValue(),"Nowy alias");
  await workspace.getByRole("button",{name:"Porzuć zmiany",exact:true}).click();

  const downloadWait=page.waitForEvent("download");
  await workspace.getByRole("button",{name:"Eksportuj katalog",exact:true}).click();
  const download=await downloadWait;
  assert.equal(download.suggestedFilename(),"vision-object-catalog.json");
  const stream=await download.createReadStream();
  let exported="";
  for await (const chunk of stream)exported+=chunk;
  const snapshot=JSON.parse(exported);
  assert.equal(snapshot.schema_version,1);
  assert.equal(snapshot.catalog.objects.length,5);
  assert.equal((await workspace.getByText("Eksport katalogu gotowy do pobrania.").count()),1);
  assert(!exported.includes('"images"'));
  const imported={...snapshot,catalog:{...snapshot.catalog,objects:[{...snapshot.catalog.objects[0],object_id:"obj-9",display_name:"Nowy obiekt",display_id:"OBJ-9"}]}};
  const upload=workspace.getByLabel("Importuj katalog");
  await details.getByLabel("Nazwa obiektu").fill("Niezapisany szkic");
  assert(await upload.isDisabled());
  await workspace.getByRole("button",{name:"Porzuć zmiany",exact:true}).click();
  await page.evaluate(()=>window.failImportConflict=true);
  page.once("dialog",dialog=>dialog.accept());
  await upload.setInputFiles({name:"catalog.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(imported))});
  await workspace.getByText("Import katalogu jest sprzeczny z istniejącymi danymi.",{exact:false}).waitFor();
  assert(!await workspace.getByRole("button",{name:"Wczytaj aktualną rewizję i zachowaj formularz",exact:true}).isVisible());
  await page.evaluate(()=>window.failImportConflict=false);
  page.once("dialog",dialog=>dialog.accept());
  await upload.setInputFiles({name:"catalog.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(imported))});
  await workspace.getByText("Import katalogu zakończony.",{exact:false}).waitFor();
  const receipt=workspace.getByRole("status").filter({hasText:"Import katalogu zakończony."});
  assert.match(await receipt.innerText(),/Katalog.*\(1\).*Historia.*\(0\)/);
  assert.deepEqual(await page.evaluate(()=>window.calls.filter(call=>call.path==="/objects/import").at(-1).body),imported);
  await page.evaluate(()=>window.catalogPageSize=50);
  await sidebar.getByLabel("Archiwalny",{exact:true}).uncheck();
  await sidebar.getByRole("combobox",{name:/^Pomieszczenie/}).selectOption("");
  await sidebar.getByRole("button",{name:"Więcej",exact:true}).click();
  await sidebar.locator("[data-catalog-object=obj-9]").waitFor();
}

async function run(room=roomFixture()) {
  const bundle = await build({
    stdin: { contents: `
      import { createRoot } from "react-dom/client";
      import { useState } from "react";
      import { SpatialMaps } from "./web-next/spatial-maps";
      import { CatalogNames, ManualObjectLink, ObjectName } from "./web-next/object-presentation";
      import { translate } from "./web-next/messages";
      import { createProjection, hitTest, PLAN_CAMERA } from "./web-next/spatial-geometry";
      import styles from "./web-next/vision.module.css";
      const t=translate("pl");
      const mapFrame={id:"grid",unit:"cell",handedness:"unknown",axes:["image_right","image_down","normal"]};
      const layer={kind:"grid",layer_id:"grid",source_id:"h40",source_revision:"s1",frame_id:"grid",status:"pending",origin:null,step:null,width:4,height:4,cells:Array(16).fill(-1)};
      const map=window.room?.map.document??{map_id:"vacuum",revision:"r1",status:"pending",schema_version:1,building:"imported-building",level:"imported-level",room:"imported-room",frame:mapFrame,sources:[{source_id:"h40",revision:"s1"}],layers:[layer]};
      const sha256=window.room?.map.sha256??"a".repeat(64);
      const ref={map_id:map.map_id,revision:map.revision,sha256};
      let objects=window.room?.objects??[];
      window.bumpObject=(id,display_name)=>{objects=objects.map(row=>row.object_id===id?{...row,revision:row.revision+1,display_name:display_name??row.display_name}:row);};
      const events=[];
      window.calls=[];
      window.conflict=false;
      window.geometry=()=>{
        const gridProjection=createProjection(mapFrame,[2,2,0],4,{...PLAN_CAMERA,zoom:2,x:12,y:-7},640,400);
        const point=[1.25,2.5,0];
        const grid=hitTest([layer],gridProjection,gridProjection.project(point));
        const metric={id:"metric",unit:"m",handedness:"right",axes:["right","up","back"]};
        const projection=createProjection(metric,[0,0,0],3,PLAN_CAMERA,640,400);
        const plane=(id,y)=>({kind:"polygon",layer_id:id,status:"validated",vertices:[[-2,y,-2],[2,y,-2],[2,y,2],[-2,y,2]]});
        const mesh={kind:"mesh",layer_id:"mesh",status:"validated",vertices:[[-1,0,-1],[1,0,-1],[0,0,1]],triangles:[[0,1,2]]};
        return {grid,orientation:gridProjection.project([0,2,0])[1]>gridProjection.project([0,1,0])[1],hits:hitTest([plane("floor",-1),plane("table",1),mesh],projection,projection.project([0,0,0]))};
      };
      const categories=[{category_id:"unknown",labels:{pl:"Nieznany",en:"Unknown",de:"Unbekannt"},status:"active"},{category_id:"chair",labels:{pl:"Krzesło",en:"Chair",de:"Stuhl"},status:"active"}];
      const frameRef={source_id:"quest",device_id:"q-device",session_id:"q-session",epoch:"epoch",sequence:1,captured_ms:123,sha256:"b".repeat(64),width:320,height:180,modality:"rgb",transport_epoch:"transport",source_frame:null};
      const canvas=document.createElement("canvas");canvas.width=320;canvas.height=180;
      const frame={...frameRef,origin:"upload",observation_capability:1,frame_ref:frameRef,images:{rgb:canvas.toDataURL()},objects:[{track_id:4,label:"chair",category_id:"chair",bbox:[32,45,144,90],score:.95,motion:"static",distance_m:null}]};
      window.originalFrameRef=frameRef;
      let decisions=window.room?[{observation_id:"e".repeat(64),decision_id:"f".repeat(64),object_id:"obj-0",catalog_revision:3,association_status:"confirmed",is_current:true,created_ms:123,evidence:{frame_ref:frameRef,raw_label:"chair",category_id:"chair",bbox:[32,45,144,90]}}]:[];
      async function request(url,init){
        const address=new URL(url,location.href);
        const path=address.pathname.split("/api/vision/v1")[1];
        const params=Object.fromEntries(address.searchParams);
        const body=init?.body?JSON.parse(init.body):null;
        window.calls.push({path,params,body,method:init?.method||"GET"});
        if(path==="/locations")return {buildings:[{id:"home",name:"Dom",is_default:true,levels:[{id:"ground",name:"I",is_default:true,rooms:[{id:"salon",name:"Salon",is_default:true}]}]}]};
        if(path==="/maps")return {maps:[{...ref,status:map.status,frame:map.frame,layer_count:map.layers.length,sources:map.sources,building:map.building,level:map.level,room:map.room}]};
        if(path==="/maps/"+map.map_id+"/"+map.revision){
          if(window.failMap)throw Error("unavailable map");
          return {document:map,sha256};
        }
        if(path==="/objects/categories")return {categories};
        if(path==="/objects/proposals")return {proposals:[],next_cursor:null};
        if(path==="/objects"&&!body){
          if(window.failCatalog)throw Error("unavailable catalog");
          const filtered=objects.filter(row=>(!params.state||row.state===params.state)&&(!params.category_id||row.category_id===params.category_id)&&(!params.room_id||row.room_id===params.room_id)&&(!params.cursor||row.object_id>params.cursor));
          const size=window.catalogPageSize??50;
          return {objects:filtered.slice(0,size),next_cursor:filtered.length>size?filtered[size-1].object_id:null};
        }
        if(path==="/objects/export")return {schema_version:1,sha256:"d".repeat(64),catalog:{objects,events,proposals:[]}};
        if(path==="/objects/import"){
          if(window.failImportConflict)throw Object.assign(Error("conflict"),{status:409});
          for(const row of body.catalog.objects){if(!objects.some(current=>current.object_id===row.object_id))objects=[...objects,row];}
          return {objects:body.catalog.objects.length,events:body.catalog.events.length,proposals:body.catalog.proposals.length};
        }
        if(path==="/objects"&&body){
          const {initial_placement,idempotency_key,...fields}=body;
          const object={object_id:"obj-1",display_id:"OBJ-1",revision:1,created_ms:123,updated_ms:123,state:"active",merged_into:null,...fields,current_placement:initial_placement?{...initial_placement,placement_id:"p1",object_id:"obj-1",status:"local",object_revision:1,created_ms:123}:null};
          objects=[object];events.push({revision:1,action:"create",created_ms:123,object,reason:null});return object;
        }
        const objectRecord=path.startsWith("/objects/obj-")&&path.split("/").length===3;
        if(objectRecord&&body){
          if(window.conflict)throw Object.assign(Error("conflict"),{status:409});
          const {expected_revision,idempotency_key,...fields}=body;
          const current=objects.find(row=>row.object_id===path.split("/").at(-1));
          const object={...current,...fields,revision:expected_revision+1};objects=objects.map(row=>row.object_id===object.object_id?object:row);return object;
        }
        if(objectRecord){
          if(window.concurrentRecord&&window.concurrentRecord.object_id===path.split("/").at(-1)){
            objects=objects.map(row=>row.object_id===window.concurrentRecord.object_id?window.concurrentRecord:row);
            window.concurrentRecord=null;
          }
          return objects.find(row=>row.object_id===path.split("/").at(-1));
        }
        if(path==="/objects/obj-1/memory"){
          const confirmed=window.calls.some(call=>call.path==="/observations/manual-link");
          const latest=window.calls.filter(call=>call.path==="/observations/manual-link").at(-1)?.body;
          return {object_id:"obj-1",name:objects[0].display_name,assigned_room:"Salon",updated_at:1800000000000,
            last_seen_at:confirmed?1800000001000:null,source_id:latest?.frame_ref?.source_id??null,source_name:confirmed?(latest?.frame_ref?.source_id==="quest"?"Meta Quest 3":"Xiaomi"):null,status:confirmed?"confirmed":"catalog_only",
            memory_version:2,confirmed_at:confirmed?1800000001000:null,observed_at:null,captured_ms:latest?.frame_ref.captured_ms??null,capture_clock:confirmed?"session_relative":null,last_seen_room:latest?.observed_room?"Salon":null};
        }
        if(path.startsWith("/objects/obj-")&&path.endsWith("/history")){
          if(window.failHistory)throw Error("unavailable history");
          const id=path.split("/")[2];
          const history=window.historyPages?.[id]??events.filter(event=>event.object.object_id===id);
          const filtered=history.filter(event=>!params.cursor||event.revision>Number(params.cursor));
          const size=window.historyPageSize??50;
          return {events:filtered.slice(0,size),next_cursor:filtered.length>size?String(filtered[size-1].revision):null};
        }
        if(path==="/observations"){
          if(window.failObservations)throw Error("unavailable observation history");
          return {observations:decisions.filter(row=>row.object_id===params.object_id).map(row=>({...row,is_current:row.is_current&&!window.supersededObservation}))};
        }
        if(path==="/objects/suggestions"){
          window.suggestionSignal=init.signal;
          const decision=decisions.find(row=>row.observation_id===params.observation_id&&row.decision_id===params.decision_id&&row.association_status==="confirmed");
          if(!decision)throw Object.assign(Error("stale"),{status:409});
          const response={observation_id:decision.observation_id,decision_id:window.badSuggestionDecision?"c".repeat(64):decision.decision_id,catalog_revision:window.badSuggestionRevision?99:decision.catalog_revision,next_cursor:params.cursor?null:"next",candidates:objects.filter(row=>row.object_id==="obj-1"||(params.cursor&&row.object_id==="obj-2")).map(row=>({...row,revision:window.badCandidateRevision?99:row.revision,category:row.object_id==="obj-1"?"compatible":"conflict",appearance:"unknown",spatial:"unknown",reason:"category"}))};
          if(window.delaySuggestions)await new Promise(resolve=>window.releaseSuggestions=resolve);
          return response;
        }
        if(path.startsWith("/observations/")&&path.endsWith("/revoke")){
          decisions=decisions.map(row=>({...row,decision_id:"revoked-1",association_status:"revoked"}));return {association_status:"revoked"};
        }
        if(path==="/observations/manual-link"){
          if(window.delayLink)await new Promise(resolve=>window.releaseLink=resolve);
          return {object_id:body.object_id,association_status:"confirmed"};
        }
        throw Error(path);
      }
      function App(){
        const [current,setCurrent]=useState(frame);
        window.nextFrame=()=>{
          const next={...frameRef,sequence:2,captured_ms:456,width:640,height:360,sha256:"c".repeat(64)};
          const canvas=document.createElement("canvas");canvas.width=640;canvas.height=360;
          setCurrent({...frame,...next,frame_ref:next,images:{rgb:canvas.toDataURL()}});
        };
        window.nextSource=()=>{
          const next={...frameRef,source_id:"xiaomi",session_id:"x-session",device_id:"x-device",epoch:"new",sequence:1};
          setCurrent({...frame,...next,frame_ref:next});
        };
        return <CatalogNames request={request} language="pl"><main className={styles.panel}><SpatialMaps request={request} uuid={()=>crypto.randomUUID()} t={t}/><ObjectName item={frame.objects[0]}/><ManualObjectLink frame={current} t={t} request={request}/></main></CatalogNames>;
      }
      createRoot(document.getElementById("app")).render(<App/>);
    `, resolveDir:root, loader:"tsx" },
    jsx:"automatic",nodePaths:[join(host,"node_modules")],bundle:true,write:false,outdir:"out",define:{"process.env.NODE_ENV":'"production"'},
  });
  const browser = await chromium.launch();
  try {
    const page=await browser.newPage({viewport:{width:1440,height:960}});
    page.setDefaultTimeout(9000);
    const errors=[];
    page.on("pageerror",error=>errors.push(error.message));
    await page.route("**/*",route=>route.fulfill({contentType:"text/html",body:"<div id='app'></div>"}));
    await page.goto("http://127.0.0.1:12345/vision?map=vacuum&revision=r1");
    for(const file of bundle.outputFiles) {
      if(file.path.endsWith(".css"))await page.addStyleTag({content:file.text});
      else await page.addScriptTag({content:file.text});
    }
    const geometry=await page.evaluate(()=>window.geometry());
    assert.equal(geometry.orientation,true);
    assert.deepEqual(geometry.grid[0].cell,[1,2]);
    assert(geometry.grid[0].point.every((value,i)=>Math.abs(value-[1.25,2.5,0][i])<1e-8));
    assert.deepEqual(geometry.hits.map(hit=>hit.layerId),["table","mesh","floor"]);
    const workspace=page.locator("[data-object-workspace]");
    await workspace.locator("canvas").waitFor();
    assert.equal(await workspace.locator("aside").last().getByLabel("Budynek",{exact:true}).inputValue(),"imported-building");
    assert.equal(await workspace.locator("aside").last().getByLabel("Pomieszczenie",{exact:true}).inputValue(),"imported-room");
    await workspace.getByLabel("Nazwa obiektu").fill("Moje krzesło");
    await workspace.locator("aside").last().getByLabel("Kategoria").selectOption("chair");
    await workspace.getByRole("button",{name:"Punkt",exact:true}).click();
    const canvas=workspace.locator("canvas");
    const box=await canvas.boundingBox();
    await canvas.click({position:{x:box.width*0.52,y:box.height*0.48}});
    await workspace.getByLabel("Współrzędne (osie mapy) image_right").waitFor();
    await workspace.getByLabel("Współrzędne (osie mapy) image_right").fill("1.25");
    await workspace.getByRole("button",{name:"Cofnij",exact:true}).first().click();
    await workspace.getByRole("button",{name:"Ponów",exact:true}).first().click();
    await workspace.getByRole("button",{name:"Zapisz obiekt",exact:true}).first().click();
    await workspace.locator("[data-catalog-object=obj-1]").waitFor();
    const saved=workspace.locator("[data-object-memory]");
    await saved.getByText("Brak potwierdzenia na obrazie",{exact:false}).waitFor();
    assert.match(await saved.innerText(),/W katalogu Salon/);
    const create=await page.evaluate(()=>window.calls.find(call=>call.path==="/objects"&&call.method==="POST").body);
    assert.equal(create.room_id,"imported-room");
    assert.equal(create.initial_placement.geometry.kind,"point");
    assert.equal(create.initial_placement.geometry.point[0],1.25);
    assert.equal(create.initial_placement.geometry.point[2],0);
    assert.equal(create.initial_placement.map.sha256,"a".repeat(64));
    await workspace.getByLabel("Nazwa obiektu").fill("Nazwa przy konflikcie");
    await page.evaluate(()=>window.conflict=true);
    await workspace.getByRole("button",{name:"Zapisz obiekt",exact:true}).first().click();
    await workspace.getByText("Inna edycja zmieniła rekord.",{exact:false}).waitFor();
    assert.equal(await workspace.getByLabel("Nazwa obiektu").inputValue(),"Nazwa przy konflikcie");
    await workspace.getByRole("button",{name:"Porzuć zmiany",exact:true}).click();
    await page.locator("[data-object-freeze]").click();
    const linking=page.locator("[data-object-link-session]");
    await page.evaluate(()=>window.nextFrame());
    await linking.getByLabel("Wykrycie").selectOption("4");
    await linking.getByLabel("Nazwa obiektu").selectOption("obj-1");
    await linking.getByRole("button",{name:"Powiąż obiekt",exact:true}).click();
    await linking.getByText("Powiązanie zapisane.").waitFor();
    const linked=await page.evaluate(()=>window.calls.find(call=>call.path==="/observations/manual-link").body);
    const memory=linking.locator("[data-object-memory]");
    await memory.getByText("Potwierdzono na obrazie · Meta Quest 3",{exact:false}).waitFor();
    assert.equal(await memory.locator("time").getAttribute("datetime"),new Date(1800000001000).toISOString());
    await memory.getByText("Czas ujęcia nieustalony").waitFor();
    await memory.getByText("Miejsce ujęcia: nieustalone").waitFor();
    assert(!("observed_room" in linked), "default catalogue room is not evidence");
    assert.equal(linked.track_id,4);
    assert.deepEqual(linked.frame_ref,await page.evaluate(()=>window.originalFrameRef));
    assert.equal(linked.catalog_revision,1);
    assert(!("bbox" in linked));
    assert.equal(await linking.getByRole("link").getAttribute("href"),"/vision?object=obj-1");
    await linking.getByRole("button",{name:"Wróć do podglądu"}).click();
    await page.locator("[data-object-freeze]").click();
    await linking.getByLabel("Nazwa obiektu").selectOption("obj-1");
    await linking.getByText("Miejsce ujęcia (opcjonalne)").click();
    await linking.getByLabel("Budynek",{exact:true}).selectOption("home");
    await linking.getByLabel("Kondygnacja",{exact:true}).selectOption("ground");
    await linking.getByLabel("Pomieszczenie",{exact:true}).selectOption("salon");
    const picture=linking.locator("img");
    const roi=await picture.boundingBox();
    await picture.scrollIntoViewIfNeeded();
    const visible=await picture.boundingBox();
    await page.mouse.move(visible.x+roi.width*.25,visible.y+roi.height*.25);
    await page.mouse.down();
    await page.mouse.move(visible.x+roi.width*.5,visible.y+roi.height*.5);
    await page.mouse.up();
    await linking.getByRole("button",{name:"Powiąż obiekt",exact:true}).click();
    await linking.getByText("Powiązanie zapisane.").waitFor();
    const manual=await page.evaluate(()=>window.calls.filter(call=>call.path==="/observations/manual-link").at(-1).body);
    assert.deepEqual(manual.bbox,[160,90,320,180]);
    assert.equal(manual.frame_ref.sequence,2);
    assert.deepEqual(manual.observed_room,{building_id:"home",level_id:"ground",room_id:"salon"});
    await memory.getByText("Miejsce ujęcia: Salon").waitFor();
    assert(!("track_id" in manual));
    await linking.getByRole("button",{name:"Wróć do podglądu"}).click();
    await page.locator("[data-object-freeze]").click();
    await linking.getByLabel("Wykrycie").selectOption("4");
    await linking.getByLabel("Nazwa obiektu").selectOption("obj-1");
    await page.evaluate(()=>window.delayLink=true);
    await linking.getByRole("button",{name:"Powiąż obiekt",exact:true}).click();
    await page.waitForFunction(()=>window.releaseLink);
    await page.evaluate(()=>window.nextSource());
    await page.locator("[data-object-freeze]").waitFor();
    await page.evaluate(()=>{window.delayLink=false;window.releaseLink();});
    assert.equal(await linking.count(),0,"late result from old source must not restore frozen session");
    await page.locator("[data-object-freeze]").click();
    await linking.getByLabel("Wykrycie").selectOption("4");
    await linking.getByLabel("Nazwa obiektu").selectOption("obj-1");
    await linking.getByRole("button",{name:"Powiąż obiekt",exact:true}).click();
    await linking.getByText("Powiązanie zapisane.").waitFor();
    await memory.getByText("Potwierdzono na obrazie · Xiaomi",{exact:false}).waitFor();
    await page.setViewportSize({width:375,height:800});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"mobile catalog overflow");
    await checkReopenedRoom(page,bundle,room);
    await checkSuggestions(page);
    await checkReopenedRoom(page,bundle,room);
    await checkOc18(page);
    await checkReopenedRoom(page,bundle,room);
    const revisionWorkspace=page.locator("[data-object-workspace]");
    const category=revisionWorkspace.locator("aside").first().getByLabel("Kategoria");
    await page.evaluate(()=>window.bumpObject("obj-0","Nowa rewizja z drugiego operatora"));
    await category.selectOption("chair");
    await revisionWorkspace.locator("[data-catalog-object=obj-0]").getByText("Nowa rewizja z drugiego operatora").waitFor();
    await revisionWorkspace.locator("[data-catalog-object=obj-0]").click();
    await category.selectOption("");
    await revisionWorkspace.locator("[data-catalog-object=obj-0]").getByText("Nowa rewizja z drugiego operatora").waitFor();
    await revisionWorkspace.locator("[data-object-suggestion-review]").waitFor();
    assert.deepEqual(errors,[]);
    console.log("Object catalog OK: inverse map hit, ambiguity, deep-linked map, atomic point placement, undo/redo, conflict, exact frame association, local dry-run suggestion dismissal, stale contexts, OC-18 paging/history/snapshot/fallback and mobile");
  } finally { await browser.close(); }
}

module.exports={run};
if(require.main===module)run().catch(error=>{console.error(error);process.exitCode=1;});
