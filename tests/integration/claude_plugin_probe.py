"""Drive an installed Claude Code plugin with a locally scripted Anthropic Messages turn."""

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
PLUGIN_SERVER = "plugin:chemspace-copilot:chemspace-copilot"
PREFIX = "mcp__plugin_chemspace-copilot_chemspace-copilot__explorer_"


def _stream(message, block, reason):
    """Encode a single text or tool-use block using the Anthropic SSE protocol."""
    if block["type"] == "tool_use":
        start = {**block, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
    else:
        start = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": block["text"]}
    events = [
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": start},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": reason, "stop_sequence": None},
            "usage": {"output_tokens": 12},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class _SelectionTurn:
    def __init__(
        self, map_ref, *, share=False, include_exports=False, example=None, compounds=None
    ):
        self.map_ref = map_ref
        self.example = example
        self.include_exports = include_exports
        self.compounds = compounds
        self.operations = (
            ["save_selection"] if map_ref else ["import_dataset", "open_map", "save_selection"]
        )
        if share:
            self.operations.append("share_selection")
        self.results = {}
        self.error = None

    def arguments(self, op):
        if op == "import_dataset" and self.example is not None:
            args = {"example": self.example}
        elif op == "import_dataset":
            folder = REPO / "src/cs_copilot/examples/explorer_v1"
            args = {
                f.replace(".", "_"): {"text": (folder / f).read_text(encoding="utf-8")}
                for f in ("registry.csv", "assays.csv", "structures.sdf")
            }
        elif op == "open_map":
            args = {"dataset_ref": self.results["import_dataset"]["dataset_ref"]}
        elif op == "share_selection":
            args = {"selection_ref": self.results["save_selection"]["selection_ref"]}
            if self.include_exports:
                args["include_exports"] = True
        else:
            args = {
                "map_ref": self.map_ref or self.results["open_map"]["map_ref"],
                **({"compounds": self.compounds} if self.compounds else {"nodes": ["N7"]}),
            }
        return args

    def prompt(self):
        prompt = (
            f"Save N7 from ChemSpace map {self.map_ref}."
            if self.map_ref
            else "Use ChemSpace Copilot to import the bundled registry, open its map and save node N7."
        )
        if self.compounds:
            prompt = (
                f"Save compounds {', '.join(self.compounds)} from ChemSpace map {self.map_ref}."
            )
        if "share_selection" in self.operations:
            prompt += (
                " Explicitly share the saved selection and give me its local handoff reference."
            )
            if self.include_exports:
                prompt += " Allow the recipient to export the selected CSV and SDF."
        return prompt

    def follow_up(self, reply):
        return None

    def next_block(self, body):
        # The second and later Messages requests contain the tools' actual returns.
        tool_results = {
            b["tool_use_id"]: b
            for m in body["messages"]
            if isinstance(m.get("content"), list)
            for b in m["content"]
            if b.get("type") == "tool_result"
        }
        for op in self.operations:
            call_id = "toolu_chemspace_" + op
            if op in self.results:
                continue
            if call_id in tool_results:
                result = tool_results[call_id]
                assert not result.get("is_error"), result["content"]
                content = result["content"]
                if isinstance(content, list):
                    content = next(b["text"] for b in content if b["type"] == "text")
                # Claude can append a host annotation after the JSON result.
                envelope, _ = json.JSONDecoder().raw_decode(content.lstrip())
                assert envelope["status"] == "success", envelope.get("error")
                self.results[op] = envelope["data"]
                continue
            name = PREFIX + op
            assert name in [
                t["name"] for t in body.get("tools", [])
            ], f"Claude did not offer {name}"
            args = self.arguments(op)
            return {"type": "tool_use", "id": call_id, "name": name, "input": args}
        return {"type": "text", "text": self.completion()}

    def completion(self):
        if "share_selection" in self.results:
            return self.results["share_selection"]["handoff_ref"]
        return "Selection saved."


class ComparisonTurn(_SelectionTurn):
    def __init__(self, left_ref, right_ref):
        super().__init__(None)
        self.operations = ["compare_selections"]
        self.refs = {"left_ref": left_ref, "right_ref": right_ref}

    def prompt(self):
        return (
            f"Compare {self.refs['left_ref']} against {self.refs['right_ref']}. "
            "Which original compounds occur in both selections?"
        )

    def arguments(self, op):
        assert op == "compare_selections"
        return self.refs

    def completion(self):
        common = self.results["compare_selections"]["source_compounds"]["both"]
        return "Both selections contain " + ", ".join(common["preview"]) + "."


def _messages(turn):
    class Messages(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, mime, payload):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            route = urlsplit(self.path).path
            if route == "/v1/messages/count_tokens":
                self.reply("application/json", b'{"input_tokens":42}')
                return
            if route != "/v1/messages":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                block = turn.next_block(body)
            except (AssertionError, KeyError, ValueError, StopIteration) as exc:
                turn.error = str(exc)
                block = {"type": "text", "text": "The test request failed."}
            reason = "tool_use" if block["type"] == "tool_use" else "end_turn"
            message = {
                "type": "message",
                "id": "msg_" + block.get("id", "done"),
                "role": "assistant",
                "model": body["model"],
                "content": [block],
                "stop_reason": reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 42, "output_tokens": 12},
            }
            if body.get("stream"):
                self.reply("text/event-stream", _stream(message, block, reason))
            else:
                self.reply("application/json", json.dumps(message).encode())

    return Messages


def _prompt(binary, project, env, turn, *, expected_tools=None):
    # Printing a prompt immediately can race asynchronous plugin discovery. The
    # official stream control channel exposes when the installed server is ready.
    args = [
        binary,
        "-p",
        "--verbose",
        "--no-session-persistence",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--permission-mode",
        "dontAsk",
        "--model",
        "claude-sonnet-4-6",
    ]
    if turn is not None:
        args.extend(["--allowedTools", *(PREFIX + op for op in turn.operations)])
    with (
        tempfile.TemporaryFile() as stderr,
        subprocess.Popen(
            args, cwd=project, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr
        ) as proc,
    ):
        incoming = queue.Queue()

        def receive():
            for line in proc.stdout:
                incoming.put(json.loads(line))
            incoming.put(None)

        threading.Thread(target=receive, daemon=True).start()

        def send(data):
            proc.stdin.write(json.dumps(data).encode() + b"\n")
            proc.stdin.flush()

        def until(predicate, timeout):
            deadline = time.monotonic() + timeout
            while True:
                try:
                    packet = incoming.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError(
                        "Claude Code did not respond to the local test host"
                    ) from None
                if packet is None:
                    stderr.seek(0)
                    raise RuntimeError(
                        "Claude Code exited: " + stderr.read()[-600:].decode(errors="replace")
                    )
                if predicate(packet):
                    return packet

        def control(subtype):
            send(
                {"type": "control_request", "request_id": subtype, "request": {"subtype": subtype}}
            )
            reply = until(
                lambda p: p.get("type") == "control_response"
                and p["response"]["request_id"] == subtype,
                45,
            )["response"]
            assert reply["subtype"] == "success", reply
            return reply["response"]

        try:
            control("initialize")
            deadline = time.monotonic() + 50
            while time.monotonic() < deadline:
                servers = control("mcp_status")["mcpServers"]
                server = next((s for s in servers if s["name"] == PLUGIN_SERVER), None)
                if server and server["status"] == "connected":
                    names = {t["name"] for t in server["tools"]}
                    if expected_tools is not None:
                        assert names == expected_tools
                    if turn is None:
                        return
                    assert {"explorer_" + op for op in turn.operations} <= names
                    break
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Installed plugin did not connect: {PLUGIN_SERVER}")

            def user_turn(prompt):
                send(
                    {
                        "type": "user",
                        "message": {"role": "user", "content": prompt},
                        "parent_tool_use_id": None,
                        "session_id": "",
                    }
                )
                result = until(lambda p: p.get("type") == "result", 120)
                assert result["subtype"] == "success" and not result.get("is_error"), result.get(
                    "result"
                )
                return result["result"]

            reply = user_turn(turn.prompt())
            confirmation = turn.follow_up(reply)
            return user_turn(confirmation) if confirmation else reply
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def save_selection(claude, project, env, map_ref=None):
    """Use Claude Code's installed MCP tools to create N7 and return the real scientific receipt."""
    binary = shutil.which(os.fspath(claude))
    assert binary, "Provide an installed Claude Code CLI"
    binary = os.path.abspath(binary)
    project = Path(project).absolute()
    project.mkdir(parents=True, exist_ok=True)
    turn = _SelectionTurn(map_ref)
    with tempfile.TemporaryDirectory(prefix="claude-profile-", dir=project.parent) as root:
        with ThreadingHTTPServer(("127.0.0.1", 0), _messages(turn)) as host:
            thread = threading.Thread(target=host.serve_forever, daemon=True)
            thread.start()
            try:
                local = {
                    **{k: env[k] for k in ("PATH", "CHEMSPACE_WORKSPACE", "SESSION_ID")},
                    "HOME": root,
                    "USERPROFILE": root,
                    "XDG_CONFIG_HOME": root,
                    "XDG_DATA_HOME": root,
                    "XDG_CACHE_HOME": root,
                    "TMPDIR": root,
                    "CLAUDE_CONFIG_DIR": str(Path(root) / "claude"),
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{host.server_port}",
                    "ANTHROPIC_API_KEY": "local-fixture-only",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "ENABLE_TOOL_SEARCH": "false",
                    "USE_S3": "false",
                    "AGNO_TELEMETRY": "false",
                    "HTTP_PROXY": "http://127.0.0.1:9",
                    "HTTPS_PROXY": "http://127.0.0.1:9",
                    "ALL_PROXY": "http://127.0.0.1:9",
                    "NO_PROXY": "localhost,127.0.0.1,::1",
                }
                for key in ("CS_COPILOT_RUN_ID", "CS_COPILOT_MCP_PROFILE", "SystemRoot", "PATHEXT"):
                    if key in env:
                        local[key] = env[key]
                for install in (
                    ["plugin", "marketplace", "add", str(REPO)],
                    ["plugin", "install", "chemspace-copilot@chemspace"],
                ):
                    proc = subprocess.run(
                        [binary, *install],
                        cwd=project,
                        env=local,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    assert proc.returncode == 0, proc.stderr or proc.stdout
                _prompt(binary, project, local, turn)
            finally:
                host.shutdown()
                thread.join(timeout=5)
    assert not turn.error, turn.error
    assert (
        list(turn.results) == turn.operations
    ), "Claude did not execute every installed plugin tool"
    data = turn.results["save_selection"]
    assert data["map_ref"] == (map_ref or turn.results["open_map"]["map_ref"])
    assert data["session_id"] == env["SESSION_ID"]
    if "CS_COPILOT_RUN_ID" in env:
        assert data["run_id"] == env["CS_COPILOT_RUN_ID"]
    assert data["selection_ref"].startswith(f"cscopilot://runs/{data['run_id']}/artifacts/")
    assert len(bytes.fromhex(data["membership_sha256"])) == 32
    return data
