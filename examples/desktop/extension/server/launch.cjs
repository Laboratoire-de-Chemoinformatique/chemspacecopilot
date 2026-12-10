"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");

function start() {
  const executable = process.env.CHEMSPACE_MCP_EXECUTABLE;
  const workspace = process.env.CHEMSPACE_WORKSPACE;
  const session = process.env.CHEMSPACE_DESKTOP_SESSION?.trim();
  const run = process.env.CHEMSPACE_DESKTOP_RUN?.trim();
  if (!executable || !path.isAbsolute(executable) || !fs.statSync(executable, { throwIfNoEntry: false })?.isFile()) {
    throw new Error("Choose the absolute path of the installed cscopilot-mcp executable.");
  }
  fs.accessSync(executable, fs.constants.X_OK);
  if (!workspace || !path.isAbsolute(workspace) || !fs.statSync(workspace, { throwIfNoEntry: false })?.isDirectory()) {
    throw new Error("Choose the absolute path of an existing ChemSpace workspace.");
  }
  const id = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  if (!session || !run || !id.test(session) || !id.test(run)) {
    throw new Error("Copy session_id and run_id from the saved selection.");
  }
  const firstEvent = path.join(workspace, "sessions", session, "workflows", run, "events", "00000001.jsonl");
  if (!fs.existsSync(firstEvent)) {
    throw new Error("The selected workspace has no saved ledger for that session and run.");
  }
  const child = spawn(executable, [
    "--transport", "stdio", "--profile", "explorer-readonly", "--session-id", session,
    "--run-id", run, "--llm-policy", "disabled", "--no-resources", "--no-prompts",
    "--no-chatgpt-compat", "--log-level", "warning"
  ], {
    env: { ...process.env, SESSION_ID: session, USE_S3: "false", AGNO_TELEMETRY: "false" },
    stdio: "inherit"
  });
  child.on("error", fail);
  child.on("exit", (code, signal) => { process.exitCode = code ?? (signal ? 1 : 0); });
  process.on("SIGTERM", () => child.kill("SIGTERM"));
  process.on("SIGINT", () => child.kill("SIGINT"));
}

function fail(error) {
  process.stderr.write(`ChemSpace Explorer: ${error.message}\n`);
  process.exitCode = 1;
}

try { start(); } catch (error) { fail(error); }
