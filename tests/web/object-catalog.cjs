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
        if(path==="/locations")return {buildings:[{id:"home",name:"Dom",is_default:true,levels:[{id:"ground",name:"I",is_default:true,rooms:[{id:"salon",name:"Salon",is_default:true}]}]}]};
        if(path==="/maps")return {maps:[{...ref,status:map.status,frame:map.frame,layer_count:map.layers.length,sources:map.sources,building:map.building,level:map.level,room:map.room}]};
        if(path==="/maps/"+map.map_id+"/"+map.revision)return {document:map,sha256};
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
        if(path==="/objects/obj-1/memory"){
          const confirmed=window.calls.some(call=>call.path==="/observations/manual-link");
          const latest=window.calls.filter(call=>call.path==="/observations/manual-link").at(-1)?.body;
          return {object_id:"obj-1",name:objects[0].display_name,assigned_room:"Salon",updated_at:1800000000000,
            last_seen_at:confirmed?1800000001000:null,source_id:latest?.frame_ref?.source_id??null,source_name:confirmed?(latest?.frame_ref?.source_id==="quest"?"Meta Quest 3":"Xiaomi"):null,status:confirmed?"confirmed":"catalog_only",
            memory_version:2,confirmed_at:confirmed?1800000001000:null,observed_at:null,captured_ms:latest?.frame_ref.captured_ms??null,capture_clock:confirmed?"session_relative":null,last_seen_room:latest?.observed_room?"Salon":null};
        }
        if(path==="/objects/obj-1/history")return {events,next_cursor:null};
        if(path==="/observations")return {observations:[]};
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
    assert.deepEqual(errors,[]);
    console.log("Object catalog OK: inverse map hit, ambiguity, deep-linked map, atomic point placement, undo/redo, conflict, exact frame association and mobile");
  } finally { await browser.close(); }
}

module.exports={run};
if(require.main===module)run().catch(error=>{console.error(error);process.exitCode=1;});
