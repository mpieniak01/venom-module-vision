/* Verify the 2D layer and physical 3D transform use the same displayed basis. */
const {createRequire} = require("node:module");
const {resolve, join} = require("node:path");
const assert = require("node:assert/strict");
const host = resolve(process.env.VENOM_WEB || join(__dirname, "../../../../web-next"));
const fromHost = createRequire(join(host, "package.json"));
const {chromium} = fromHost("playwright");
const {build} = fromHost("esbuild");
const root = resolve(__dirname, "../..");

async function run() {
  const bundle = await build({
    stdin: {
      contents: `
        import {createRoot} from "react-dom/client";
        import {useState} from "react";
        import {ReferenceLayoutView} from "./web-next/spatial-reference-layout";
        import {SharedOccupancy} from "./web-next/spatial-room-occupancy";
        import {ModelCaptureStatus,useVisualVariant} from "./web-next/spatial-model-status";
        import {translate} from "./web-next/messages";
        const mapRef = {map_id:"quest",revision:"r1",sha256:"a".repeat(64)};
        const group_id = "b".repeat(64), result_id = "c".repeat(64), group_sha256 = "d".repeat(64);
        const layout = {
          quest:mapRef,h40:{...mapRef,map_id:"h40",sha256:"e".repeat(64)},
          floor:[[0,0],[4,0],[4,4],[0,4]], furniture:[], h40_contours:[],
          rug_visible_area:[[0,0],[1,0],[1,1]], rug_edges:[], rug_pattern:[],
          calibration_outline:[[0,0],[1,0],[1,1],[0,1]], cabinet_front:[[0,0],[1,1]],
          rider:{position:[1,1],heading_point:[2,1],cabinet_projection:[3,1],distance_m:2},
          fit:{plane_holdout_rmse_m:.1,lateral_estimate_difference_m:.1,h40_bbox_rmse_m:.1,h40_room_iou:.8},
          robot_model:{status:"estimated",navigation_qualified:false,
            fixed_start:{point_id:"G",position_xy_m:[.05,.05],heading_point_xy_m:[.1,.05]},
            grid:{origin_xy_m:[0,0],cell_m:.05,width:2,height:2,evidence:["01","24"],occupied_candidate_cells:3,unknown_cells:1},
            landmarks:{floor:[[0,0],[.1,0],[.1,.1],[0,.1]],cabinet_front:[[0,0],[.1,0]],furniture:[],rug_edges:[],rug_pattern:[],rider_reference:[[0,0],[.05,0]]},
            architectural_surfaces:[{layer_id:"wall",source:"group_scene",semantic:"wall",vertices_right_up_back_m:[[0,0,0],[1,0,0],[1,2,0],[0,2,0]]}]},
          quest_supplement:{status:"estimated",operation_id:"op",floor:[[1,-3],[2,-3],[2,-4]],furniture:[],
            transform:{rotation:[[1,0,0],[0,1,0],[0,0,1]],translation_m:[1,2,3]},
            fit:{floor_rmse_m:.1,floor_max_m:.2,orthogonal_floor_rmse_m:.1,door_check_max_m:.1,window_check_max_m:.1,ceiling_check_max_m:.1,continuation_rmse_m:.001,continuation_polygon_count:11},
            group_model:{group_id:"group",result_id:"exact",colored_vertices:123,texture:{area_fraction:.6,textured_area_m2:12,total_area_m2:20,depth_supported_area_m2:10,scene_visibility_only_area_m2:2}}}
        };
        const baseline = {...layout.quest_supplement.group_model,group_id,result_id,group_sha256,map_ref:mapRef,glb_sha256:"f".repeat(64)};
        const selected = {...baseline,result_id:"7".repeat(64),glb_sha256:"8".repeat(64),texture:{...baseline.texture,area_fraction:.7}};
        const room = {building:"home",level:"1",room:"salon"};
        const refRoom = {building_id:room.building,level_id:room.level,room_id:room.room};
        const context = {context_revision:"rev",room:refRoom,shared_space_ref:null,readiness:{offline_planning:true,reasons:[]},
          reference_layout:{...layout,quest_supplement:{...layout.quest_supplement,group_model:baseline}}};
        const occupancy = {context_revision:"rev",shared_space_ref:null,status:"estimated",sources:[],
          grid:{origin_xy_m:[0,0],cell_m:.05,width:2,height:2,cells:[0,1,-1,0],legend:{}},reason:null};
        const attempts = [
          {capture_id:"cap1",manifest_sha256:"1".repeat(64),transfer_status:"committed",started_at:"2027-01-01T10:00:00Z"},
          {capture_id:"cap2",manifest_sha256:"2".repeat(64),transfer_status:"committed",started_at:"2027-01-02T10:00:00Z"},
        ];
        window.variantCalls = 0;
        window.variantMode = "selected";
        const request = async path => {
          if (path.includes("visual-variant")) {
            window.variantCalls++;
            return {schema_version:1,status:window.variantMode,model:window.variantMode === "selected" ? selected : null};
          }
          return {schema_version:1,sessions:[],attempts,results:[{result_id,operation_id:"op",group_id,map_ref:mapRef,room:refRoom,artifacts:[],
            accepted_captures:[{capture_id:"cap1",manifest_sha256:"1".repeat(64)}],rejected_captures:[]}]};
        };
        function Workspace() {
          const [active,setActive] = useState(true);
          const [mode,setMode] = useState("passability");
          const variant = useVisualVariant(request,room,context,active,"pl");
          return <div data-workspace-fixture>
            <button onClick={()=>setActive(!active)}>Toggle workspace</button>
            {active && <><ModelCaptureStatus request={request} room={room} context={context} t={translate("pl")} lang="pl" onHistory={()=>{}}/>
              <SharedOccupancy context={context} occupancy={occupancy} controls={null} t={translate("pl")} lang="pl" refresh={()=>{}}
                mode={mode} onMode={setMode} onOpenSource={()=>{}} onHistory={()=>{}} visualLayout={variant.layout} visualNote={variant.note}/></>}
          </div>;
        }
        const root = createRoot(document.getElementById("app"));
        root.render(<ReferenceLayoutView layout={layout} lang="pl"/>);
        window.showWorkspace = ()=>root.render(<Workspace/>);
        window.showConcave = ()=>root.render(<ReferenceLayoutView key="concave" layout={{...layout,
          cabinet_front:[[0,0],[0,1]],floor:[[0,0],[6,0],[6,6],[4,6],[4,2],[2,2],[2,6],[0,6]]}} lang="pl"/>);
      `,
      resolveDir: root,
      loader: "tsx",
    },
    jsx: "automatic", nodePaths: [join(host, "node_modules")], bundle: true, write: false,
    define: {"process.env.NODE_ENV": '"production"'},
    plugins: [{name:"observe-model-transform", setup(builder) {
      builder.onLoad({filter:/\.module\.css$/}, () => ({loader:"js",contents:"export default {}"}));
      builder.onResolve({filter:/^\.\/spatial-textured-model$/}, () => ({path:"model",namespace:"fixture-model"}));
      builder.onLoad({filter:/.*/,namespace:"fixture-model"}, () => ({
        loader:"jsx", resolveDir:root,
        contents:`export function TexturedRoomModel({url,transform,interiorPoint}) {
          return <output data-transform={JSON.stringify(transform)} data-interior={JSON.stringify(interiorPoint)} data-model-url={url}/>;
        }`,
      }));
    }}],
  });
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.setContent('<div id="app"></div>');
    await page.addScriptTag({content:bundle.outputFiles[0].text});
    const model = page.locator("[data-model-url]");
    assert.equal(await model.count(), 0);
    const polygon = page.locator("[data-quest-supplement-layer] polygon");
    await polygon.waitFor();
    const svgPoint = (await polygon.getAttribute("points")).split(" ")[0].split(",").map(Number);
    const overlay = page.getByRole("checkbox",{name:"Quest · nowy skan"});
    await overlay.uncheck();
    assert.equal(await polygon.count(), 0);
    await overlay.check();
    assert.equal(await polygon.count(), 1);
    await page.getByRole("button",{name:"2D · przejezdność"}).click();
    await page.locator("[data-robot-room-model] svg").waitFor();
    assert.equal(await polygon.count(), 0);
    assert.equal(await model.count(), 0);
    await page.getByRole("button",{name:"3D · uproszczone"}).click();
    const geometry = page.locator("[data-room-simplified-geometry] canvas");
    await geometry.waitFor();
    assert.equal(await page.locator("[data-robot-room-model]").count(), 0);
    assert.ok(await geometry.evaluate(canvas => {
      const pixels = canvas.getContext("2d").getImageData(0,0,canvas.width,canvas.height).data;
      return pixels.some((value, i) => i % 4 === 1 && value > 100);
    }));
    await page.getByRole("button",{name:"3D · tekstury"}).click();
    await model.waitFor({state:"attached"});
    assert.equal(await geometry.count(), 0);
    assert.equal(await model.getAttribute("data-model-url"), "/api/vision/v1/reconstruction/operations/op/groups/group/results/exact/artifacts/glb");
    const transform = JSON.parse(await model.getAttribute("data-transform"));
    const origin = transform.translation_m;
    // Both x and z match the actual projection of the 3D source origin. SVG flips -z back to z.
    assert.ok(Math.abs(origin[0]-svgPoint[0]) < 1e-10);
    assert.ok(Math.abs(origin[2]-svgPoint[1]) < 1e-10);
    assert.equal(origin[1], 2);
    assert.ok(Math.abs(transform.rotation[0][2] - Math.SQRT1_2) < 1e-10);
    assert.ok(Math.abs(transform.rotation[2][0] + Math.SQRT1_2) < 1e-10);
    assert.ok(await page.getByText(/Powierzchnia z teksturą: 60\.0%/).isVisible());
    assert.ok(await page.getByText(/Pokrycie potwierdzone głębią: 10\.0/).isVisible());
    assert.ok(await page.getByText(/Pokrycie z widoczności sceny \(szacunkowe\): 2\.0/).isVisible());
    await page.getByRole("button",{name:"2D · układ"}).click();
    await polygon.waitFor();
    assert.equal(await model.count(),0);
    await page.evaluate(()=>window.showConcave());
    await page.getByRole("button",{name:"3D · tekstury"}).click();
    await model.waitFor({state:"attached"});
    assert.deepEqual(JSON.parse(await model.getAttribute("data-interior")),[1,-3]);
    await page.evaluate(()=>window.showWorkspace());
    await page.locator("[data-model-capture-status]").waitFor();
    assert.ok(await page.getByText("Zapisane pomiary Quest: 2").isVisible());
    assert.ok(await page.getByText("Wykorzystane w modelu: 1").isVisible());
    assert.ok(await page.getByText("Najnowszy zapisany pomiar nie jest jeszcze uwzględniony w aktualnym modelu.").isVisible());
    const canvas = page.locator("[data-shared-occupancy]");
    await canvas.waitFor();
    await page.locator("[data-fixed-start-g]").waitFor();
    assert.equal(await geometry.count(),0);
    await canvas.focus();
    await canvas.press("ArrowRight");
    await page.locator("[data-cell-evidence]").waitFor();
    await page.getByRole("button",{name:"3D · tekstury"}).click();
    await model.waitFor({state:"attached"});
    assert.equal(await canvas.count(),0);
    assert.equal(await model.getAttribute("data-model-url"),"/api/vision/v1/reconstruction/operations/op/groups/"+"b".repeat(64)+"/results/"+"7".repeat(64)+"/artifacts/glb");
    await page.getByText("Wybrany wariant wizualny",{exact:true}).waitFor();
    assert.equal(await page.evaluate(()=>window.variantCalls),1);
    await page.getByRole("button",{name:"Toggle workspace"}).click();
    assert.equal(await model.count(),0);
    await page.evaluate(()=>{window.variantMode="unavailable"});
    await page.getByRole("button",{name:"Toggle workspace"}).click();
    await page.getByText("Wariant wizualny niedostępny. Wyświetlany zapis bazowy.").waitFor();
    assert.equal(await model.getAttribute("data-model-url"),"/api/vision/v1/reconstruction/operations/op/groups/"+"b".repeat(64)+"/results/"+"c".repeat(64)+"/artifacts/glb");
    assert.equal(await page.evaluate(()=>window.variantCalls),2);
    const planar = await build({
      stdin:{contents:`import {createRoot} from "react-dom/client";
        import {TexturedRoomModel} from "./web-next/spatial-textured-model";
        import {translate} from "./web-next/messages";
        createRoot(document.getElementById("app")).render(<TexturedRoomModel url="/planar.glb" t={translate("pl")}/>);`,resolveDir:root,loader:"tsx"},
      jsx:"automatic",nodePaths:[join(host,"node_modules")],bundle:true,write:false,
      define:{"process.env.NODE_ENV":'"production"'},
      plugins:[{name:"css-fixture",setup(builder){builder.onLoad({filter:/\.module\.css$/},()=>({loader:"js",contents:"export default {}"}));}}],
    });
    const positions = Buffer.from(new Float32Array([0,0,0, 2,0,0, 0,2,0]).buffer);
    const gltf = {asset:{version:"2.0"},scene:0,scenes:[{nodes:[0]}],nodes:[{mesh:0}],meshes:[{primitives:[{attributes:{POSITION:0}}]}],
      buffers:[{byteLength:positions.length,uri:"data:application/octet-stream;base64,"+positions.toString("base64")}],
      bufferViews:[{buffer:0,byteOffset:0,byteLength:positions.length}],accessors:[{bufferView:0,componentType:5126,count:3,type:"VEC3",min:[0,0,0],max:[2,2,0]}]};
    const planarPage = await browser.newPage();
    await planarPage.route("http://fixture/**", route => route.request().url().endsWith(".glb") ?
      route.fulfill({contentType:"model/gltf+json",body:JSON.stringify(gltf)}) :
      route.fulfill({contentType:"text/html",body:'<div id="app"></div><style>[data-textured-model] canvas { width:400px;height:300px; }</style>'}));
    await planarPage.goto("http://fixture/");
    await planarPage.addScriptTag({content:planar.outputFiles[0].text});
    await planarPage.getByRole("button",{name:"Otwórz model 3D z teksturami"}).click();
    await planarPage.locator("[data-textured-model=ready]").waitFor();
    assert.ok(await planarPage.getByRole("button",{name:"Widok z wnętrza"}).isDisabled());
    assert.equal(await planarPage.getByRole("button",{name:"Widok ogólny"}).getAttribute("aria-pressed"),"true");
    await planarPage.getByRole("button",{name:"Zamknij model 3D"}).click();
    assert.equal(await planarPage.locator("canvas").count(),0);
    await planarPage.close();
    console.log("Quest reference layout: exclusive previews, actual 3D surfaces, matching 2D/3D rotation, exact GLB URL, layer toggle and texture evidence OK");
  } finally {await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
