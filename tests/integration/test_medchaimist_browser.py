"""Opt-in check of the installed MedChAImist workbench and its native scatter and tables."""

import hashlib
import json
import os
import re
import selectors
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error, request
from urllib.parse import parse_qs, urlsplit

import pytest

from .test_medchaimist_handoff import EXAMPLE, config, run_host_command


@contextmanager
def discovery_only_model():
    """0.5.3 gates the workbench on model discovery. This fixture cannot run a model."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(("GET", self.path))
            if self.path != "/v1/models":
                self.send_error(404)
                return
            body = b'{"object":"list","data":[{"id":"catalog-only"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            requests.append(("POST", self.path))
            self.send_error(405)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as catalog:
        thread = threading.Thread(target=catalog.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{catalog.server_port}/v1"
        finally:
            catalog.shutdown()
            thread.join()
    assert set(requests) == {("GET", "/v1/models")}


def sample_run(tmp_path, env, cli):
    evidence = os.getenv("CHEMSPACE_BROWSER_SELECTION_JSON")
    if evidence:
        # Allows a run saved by the installed Codex plugin to drive the same check.
        saved = json.loads(Path(evidence).read_text())
        return saved["workspace"], saved
    workspace = tmp_path / "chemspace"
    env = {**env, "CHEMSPACE_WORKSPACE": str(workspace), "SESSION_ID": "lab", "USE_S3": "false"}

    def explorer(*args):
        result = subprocess.run(
            [cli, "explorer", *args],
            env=env,
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        return json.loads(result.stdout)

    dataset = explorer("import", "--reference")
    mapped = explorer("map", "--dataset", dataset["dataset_ref"])
    saved = explorer("save", "--map", mapped["map_ref"], "--node", "N7", "--name", "Stereo pair")
    return workspace, saved


def read_launch_token(process, url):
    # The real host prints the link once. Keep it in memory and out of test output.
    with selectors.DefaultSelector() as readable:
        readable.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and readable.select(deadline - time.monotonic()):
            line = process.stdout.readline()
            if not line:
                break
            if line.startswith(f"MedChAImist on {url}/?"):
                return parse_qs(urlsplit(line.strip().split(" ", 2)[2]).query)["token"][0]
    pytest.fail("MedChAImist did not print its local launch link")


@contextmanager
def workbench(interpreter, env, tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(
        [
            interpreter,
            "-m",
            "medchaimist",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-browser",
        ],
        env=env,
        cwd=tmp_path,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            token = read_launch_token(process, url)
            for _ in range(300):
                try:
                    with request.urlopen(f"{url}/api/health", timeout=1):
                        pytest.fail("Started workbench accepted an anonymous API request")
                except error.HTTPError as exc:
                    assert exc.code == 401
                    break
                except error.URLError:
                    if process.poll() is not None:
                        pytest.fail("MedChAImist exited before serving its login page")
                    time.sleep(0.2)
            else:
                pytest.fail("Timed out starting MedChAImist on loopback")
            yield url, token
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_UI_PYTHON"),
    reason="Set MEDCHAIMIST_UI_PYTHON to a full MedChAImist[mcp] installation",
)
def test_saved_selection_in_native_workbench(tmp_path):
    from playwright.sync_api import sync_playwright

    interpreter = os.environ["MEDCHAIMIST_UI_PYTHON"]
    cli = shutil.which("cscopilot")
    server = shutil.which("cscopilot-mcp")
    assert cli and server, "Activate a full ChemSpace MCP environment"
    host_vars = {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "SYSTEMROOT",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in host_vars}
    env.update(
        {
            "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
            "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
            "AGNO_TELEMETRY": "false",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
    )
    workspace, saved = sample_run(tmp_path, env, cli)
    env["MCP_SERVERS_JSON"] = json.dumps(
        config(workspace, saved["session_id"], saved["run_id"], server)
    )
    imported = run_host_command(
        tmp_path,
        interpreter,
        env,
        [str(EXAMPLE), "show", saved["selection_ref"], "--include-depictions"],
    )
    assert imported["membership_sha256"] == saved["membership_sha256"]

    with discovery_only_model() as catalog, sync_playwright() as playwright:
        host_env = {**env, "LOCAL_ENDPOINTS": catalog}
        for _ in range(2):
            with workbench(interpreter, host_env, tmp_path) as (url, token):
                inspect_import(playwright, url, token, saved, imported)


def inspect_import(playwright, url, token, saved, imported):
    from playwright.sync_api import expect

    executable = shutil.which("chromium") or playwright.chromium.executable_path
    browser = playwright.chromium.launch(executable_path=executable)
    try:
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.set_default_timeout(45000)
        page.goto(url)
        page.get_by_label("Token", exact=True).fill(token)
        page.get_by_role("button", name="Open", exact=True).click()
        session = page.get_by_role("button", name=re.compile("^" + re.escape(imported["title"])))
        session.click()
        for number, record in enumerate(imported["depictions"]["records"], 1):
            label = (
                f"Drawing {number} · Compound {record['compound_id']} · Batch {record['batch_id']}"
            )
            expect(page.get_by_text(label, exact=True)).to_be_visible()
            drawing = page.get_by_role("img", name=f"ChemSpace source drawing {number}", exact=True)
            expect(drawing).to_be_visible()
            drawing.evaluate("(img) => img.decode()")
            assert drawing.evaluate("(img) => [img.naturalWidth, img.naturalHeight]") == [320, 220]
            fetched = page.request.get(drawing.evaluate("(img) => img.currentSrc"))
            assert fetched.ok and fetched.headers["content-type"].startswith("image/png")
            assert hashlib.sha256(fetched.body()).hexdigest() == record["sha256"]
        if output := os.getenv("CHEMSPACE_MEDCHAIMIST_DEPICTIONS_SCREENSHOT"):
            page.get_by_role(
                "img", name="ChemSpace source drawing 1", exact=True
            ).scroll_into_view_if_needed()
            page.screenshot(path=output, animations="disabled")
        gallery = page.locator("aside").filter(
            has=page.get_by_role("button", name=re.compile(r"^Artifacts"))
        )
        # The host shows replayed artifacts under "This turn" as well as its saved group.
        replay = gallery.get_by_role("button", name=re.compile("This turn"))
        if replay.is_visible():
            replay.click()
        gallery = gallery.locator("section").filter(
            has=page.get_by_role("button", name=re.compile(re.escape(imported["title"])))
        )
        scatter = gallery.locator('svg[role="img"]').filter(has=page.locator("circle"))
        expect(scatter).to_be_visible(timeout=45000)
        expect(scatter.locator("circle")).to_have_count(9)
        assert any(
            "N7" in point and "Selected" in point
            for point in scatter.locator("circle title").all_text_contents()
        )
        for observation, relation, value in (
            ("r01", "=", "10"),
            ("r02", "<", "10"),
            ("r03", "=", "20"),
        ):
            row = gallery.get_by_role("row").filter(
                has=page.get_by_role("cell", name=observation, exact=True)
            )
            for field in (relation, value, "nM"):
                expect(row.get_by_role("cell", name=field, exact=True)).to_be_visible()
        for compound, smiles in (("A1", "C[C@H](O)C(=O)O"), ("B1", "C[C@@H](O)C(=O)O")):
            record = gallery.get_by_role("row").filter(
                has=page.get_by_role("cell", name=compound, exact=True)
            )
            expect(record.get_by_role("cell", name=smiles, exact=True)).to_be_visible()
        expect(
            gallery.get_by_role("cell", name=saved["membership_sha256"], exact=True)
        ).to_be_visible()
        if output := os.getenv("CHEMSPACE_BROWSER_SCREENSHOT"):
            # Resize the native artifacts pane with its normal drag control.
            separator = page.get_by_role("separator", name="Resize artifacts")
            box = separator.bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x - 320, y, steps=12)
            page.mouse.up()
            scatter.scroll_into_view_if_needed()
            page.mouse.move(12, 12)
            page.screenshot(path=output, animations="disabled")
    finally:
        browser.close()
