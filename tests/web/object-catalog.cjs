/* Synthetic operator-only tests; no physical sources or live network. */
const assert = require("node:assert/strict");
const { createRequire } = require("node:module");
const { resolve, join } = require("node:path");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const { chromium } = fromHost("playwright");
const { build } = fromHost("esbuild");
const root = resolve(__dirname, "../..");

async function run() {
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
      const map={map_id:"vacuum",revision:"r1",status:"pending",schema_version:1,frame:mapFrame,sources:[{source_id:"h40",revision:"s1"}],layers:[layer]};
      const sha256="a".repeat(64);
      const ref={map_id:map.map_id,revision:map.revision,sha256};
      let objects=[];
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
      async function request(url,init){
        const path=new URL(url,location.href).pathname.split("/api/vision/v1")[1];
        const body=init?.body?JSON.parse(init.body):null;
        window.calls.push({path,body,method:init?.method||"GET"});
        if(path==="/maps")return {maps:[{...ref,status:map.status,frame:mapFrame,layer_count:1,sources:map.sources}]};
        if(path==="/maps/vacuum/r1")return {document:map,sha256};
        if(path==="/objects/categories")return {categories};
        if(path==="/objects/proposals")return {proposals:[],next_cursor:null};
        if(path==="/objects"&&!body)return {objects,next_cursor:null};
        if(path==="/objects"&&body){
          const {initial_placement,idempotency_key,...fields}=body;
          const object={object_id:"obj-1",display_id:"OBJ-1",revision:1,created_ms:123,updated_ms:123,state:"active",merged_into:null,...fields,current_placement:initial_placement?{...initial_placement,placement_id:"p1",object_id:"obj-1",status:"local",object_revision:1,created_ms:123}:null};
          objects=[object];events.push({revision:1,action:"create",created_ms:123,object,reason:null});return object;
        }
        if(path==="/objects/obj-1"&&body){
          if(window.conflict)throw Object.assign(Error("conflict"),{status:409});
          const {expected_revision,idempotency_key,...fields}=body;
          const object={...objects[0],...fields,revision:expected_revision+1};objects=[object];return object;
        }
        if(path==="/objects/obj-1")return objects[0];
        if(path==="/objects/obj-1/history")return {events,next_cursor:null};
        if(path==="/observations")return {observations:[]};
        if(path==="/observations/manual-link")return {object_id:body.object_id,association_status:"confirmed"};
        throw Error(path);
      }
      function App(){
        const [current,setCurrent]=useState(frame);
        window.nextFrame=()=>{
          const next={...frameRef,sequence:2,captured_ms:456,width:640,height:360,sha256:"c".repeat(64)};
          const canvas=document.createElement("canvas");canvas.width=640;canvas.height=360;
          setCurrent({...frame,...next,frame_ref:next,images:{rgb:canvas.toDataURL()}});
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
    const create=await page.evaluate(()=>window.calls.find(call=>call.path==="/objects"&&call.method==="POST").body);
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
    assert.equal(linked.track_id,4);
    assert.deepEqual(linked.frame_ref,await page.evaluate(()=>window.originalFrameRef));
    assert.equal(linked.catalog_revision,1);
    assert(!("bbox" in linked));
    assert.equal(await linking.getByRole("link").getAttribute("href"),"/vision?object=obj-1");
    await linking.getByRole("button",{name:"Wróć do podglądu"}).click();
    await page.locator("[data-object-freeze]").click();
    await linking.getByLabel("Nazwa obiektu").selectOption("obj-1");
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
    assert(!("track_id" in manual));
    await page.setViewportSize({width:375,height:800});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"mobile catalog overflow");
    assert.deepEqual(errors,[]);
    console.log("Object catalog OK: inverse map hit, ambiguity, deep-linked map, atomic point placement, undo/redo, conflict, exact frame association and mobile");
  } finally { await browser.close(); }
}

module.exports={run};
if(require.main===module)run().catch(error=>{console.error(error);process.exitCode=1;});
