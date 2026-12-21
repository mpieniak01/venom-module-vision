"""Exercise the real host registry and UI against an isolated, temporary Vision API."""

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT.parents[1]
WEB = HOST / "web-next"


def build_app():
    sys.path.insert(0, str(HOST))
    from venom_core.services.module_registry import (
        SETTINGS,
        include_optional_api_routers,
        validate_optional_modules_config,
    )

    config = SimpleNamespace(
        API_OPTIONAL_MODULES="manifest:" + str(ROOT / "module.json"),
        CORE_MODULE_API_VERSION=SETTINGS.CORE_MODULE_API_VERSION,
        CORE_RUNTIME_VERSION=SETTINGS.CORE_RUNTIME_VERSION,
    )
    errors = validate_optional_modules_config(config)
    if errors:
        raise RuntimeError(errors)
    app = FastAPI()
    if include_optional_api_routers(app, config) != ["vision"]:
        raise RuntimeError(app.state.optional_module_diagnostics)
    print("Venom router and manifest OK", flush=True)
    return app


def check_generator():
    with tempfile.TemporaryDirectory(prefix="vision-offline-") as work:
        web = Path(work) / "web-next"
        (web / "scripts").mkdir(parents=True)
        (web / "node_modules").mkdir()
        repo = Path(work) / "modules" / ROOT.name
        repo.mkdir(parents=True)
        shutil.copy(ROOT / "module.json", repo)
        shutil.copytree(ROOT / "web-next", repo / "web-next")
        for script in (
            "prepare-optional-module-node-paths.mjs",
            "generate-optional-modules.mjs",
        ):
            shutil.copy(WEB / "scripts" / script, web / "scripts")
            subprocess.run(["node", "scripts/" + script], cwd=web, check=True)
        generated = web / "lib" / "generated"
        info = (generated / "optional-modules.generated.ts").read_text()
        loader = (
            generated / "optional-module-components.generated.server.ts"
        ).read_text()
        if (
            '"/vision"' not in info
            or "NEXT_PUBLIC_FEATURE_VISION" not in info
            or "@/optional-modules/venom-module-vision/page" not in loader
        ):
            raise RuntimeError("Vision registration failed")
        print("Venom isolated frontend registry OK", flush=True)


async def main():
    check_generator()
    config = uvicorn.Config(build_app(), log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        service = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if service.done():
                        raise RuntimeError("Fixture startup failed")
                    await asyncio.sleep(0.05)
            origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
            await asyncio.to_thread(
                subprocess.run,
                ["node", "tests/web/panel.cjs"],
                cwd=ROOT,
                env={**os.environ, "VISION_TEST_ORIGIN": origin},
                timeout=120,
                check=True,
            )
        finally:
            server.should_exit = True
            await service


if __name__ == "__main__":
    os.environ.update(ENV_FILE="/dev/null", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    asyncio.run(main())
