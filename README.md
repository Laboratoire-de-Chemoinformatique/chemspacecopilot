<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark_readme.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/logo_light_readme.png">
    <img src="docs/logo_light_readme.png" alt="ChemSpace Copilot" width="720"/>
  </picture>
</p>

<h1 align="center">ChemSpace Copilot</h1>

<p align="center">
  <strong>Multi-agent system for chemical space analysis</strong><br>
  <a href="https://laboratoire-de-chemoinformatique.github.io/chemspacecopilot/">Documentation</a> ·
  <a href="https://chemrxiv.org/doi/full/10.26434/chemrxiv.15000527/v1">Preprint (ChemRxiv)</a>
</p>

<p align="center">
  <a href="https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/actions/workflows/ci.yml"><img src="https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/commits/main"><img src="https://img.shields.io/github/last-commit/Laboratoire-de-Chemoinformatique/chemspacecopilot" alt="Last commit"></a>
  <a href="https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/stargazers"><img src="https://img.shields.io/github/stars/Laboratoire-de-Chemoinformatique/chemspacecopilot" alt="Stars"></a>
  <a href="https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/issues"><img src="https://img.shields.io/github/issues/Laboratoire-de-Chemoinformatique/chemspacecopilot" alt="Issues"></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Laboratoire-de-Chemoinformatique/chemspacecopilot" alt="License"></a>
  <a href="https://github.com/psf/black"><img src="https://img.shields.io/badge/code%20style-black-000000.svg" alt="Code style: black"></a>
  <a href="https://pre-commit.com/"><img src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit" alt="Pre-commit"></a>
  <a href="https://docs.agno.com/"><img src="https://img.shields.io/badge/framework-Agno-purple" alt="Framework: Agno"></a>
  <a href="https://laboratoire-de-chemoinformatique.github.io/chemspacecopilot/"><img src="https://img.shields.io/badge/docs-mkdocs-blue" alt="Docs"></a>
</p>

> **Warning**
> This repository is under active development. APIs, agent behavior, and project structure may change without notice.

---

## Overview

ChemSpace Copilot combines language-model coordination with deterministic
cheminformatics tools. The default [Agno](https://docs.agno.com/) team
coordinates seven specialists for ChEMBL retrieval, GTM workflows, downstream
analysis, reporting, molecular design, peptide design, and retrosynthesis. An
optional MCP server exposes the same scientific core to external reasoning
clients. A separate robustness agent and a single-agent ablation baseline are
registered outside the production team. The GTM engine is provided by
[ChemographyKit](https://github.com/Laboratoire-de-Chemoinformatique/ChemographyKit).

```text
Chainlit / CLI ──► Agno coordinator ──► 7 specialists ──┐
                                                       ├─► tools ─► events/artifacts
External client ──► MCP profiles and adapters ─────────┘
                         ▲                    ▲
                         └── skills/workflows ┘
```

## Features

- **7 Runtime Agents + Evaluation/Ablation Factories** — Seven production specialists, a separate robustness evaluator, and a controlled single-agent baseline
- **Generative Topographic Mapping** — Dimensionality reduction and visualization of chemical space via [ChemographyKit](https://github.com/Laboratoire-de-Chemoinformatique/ChemographyKit)
- **Molecular and Peptide Generation** — Molecular Designer small-molecule generation with autoencoder and LLM engines plus Peptide Designer generation with WAE and LLM engines, interpolation, and GTM-guided targeting
- **S3/MinIO Integration** — Session-scoped cloud storage with local filesystem fallback
- **Chainlit Interface** — WebSocket-based real-time chat with password authentication, file upload, and inline molecule rendering
- **Artifact-backed Runs** — Event-sourced workflow state, checksummed artifacts, and
  session-local chat context; cross-session agent memory is disabled
- **Robustness Testing** — Framework for validating prompt variation handling with semantic similarity scoring

## Quick Start

### Project ChEMBL onto an NCI reference GTM

From a Python 3.12 environment at the repository root, run

```sh
python -m pip install ./packaging/explorer
chemspace-explorer demo --html gtm.html
```

Open `gtm.html` locally. The GTM was fitted on 1,024 NCI structures. Pink rings mark 897 human EGFR compounds from ChEMBL 37 projected onto that frozen model. Drag a rectangle, switch between libraries and inspect the structures and qualified measurements. The HTML works offline without model credentials. [Dataset, fit and commands](docs/getting-started/explorer.md#compare-chembl-and-nci-on-one-gtm)

### Claude Code and Codex plugins

For Explorer, install the CPU package with its MCP extra in a Python 3.12 environment. From a source checkout, run:

```sh
python -m pip install './packaging/explorer[mcp]'
chemspace-explorer setup codex claude
```

Choose one or both client names. From an existing full ChemSpace installation, use `cscopilot setup codex claude`. Both packages register the client's local plugin.

Start Codex or Claude Code normally with your subscription. Ask “Use ChemSpace to import gtm-v1, open the NCI reference GTM and show me the ChEMBL and NCI compounds at N6.” The plugin starts a local ChemSpace server. Image-capable clients receive PNG drawings with the original compound and batch IDs. [Install and use the plugins](plugins/chemspace-copilot/README.md)

For your own registry and assay CSVs, preview the exact column mapping, sample records and exclusions before importing. After review, import with the preview checksum to confirm the files and mapping still match. You can do both in one writable Explorer chat or with the CLI. [Preview and import your records](docs/getting-started/explorer.md#import-your-records)

To share a saved region, ask the first client for a local handoff link. By default the link lets a second chat inspect the selected structures and measurements. If you also want the files, ask the first client to **include exports of the selected structures and original assay rows**. Paste that link into a fresh writable Codex or Claude Code chat and ask it to export the SDF and CSV. ChemSpace records the files and their manifest in the receiving run. Both clients use the same OS account and private local workspace. [Try the two-chat example](plugins/chemspace-copilot/README.md#open-a-saved-selection-in-another-client)

For a separate synthetic assay check, open the illustrative `explorer-v1` fixture and ask **“Compare node N7 with compounds B and C. Show which compounds and assay observations are shared.”** Explorer can show both selections on one scale inside a compatible MCP App or save the comparison as a PNG from the CLI. [Compare two saved selections](docs/getting-started/explorer.md#compare-two-saved-selections)

You can take that comparison into a fresh client. Ask Claude Code to save N7 as the first selection and compounds B and C as the second, then to share a local link for each. Give both links to Codex or MedChAImist and ask **“Which compounds, batches and observations do these selections have in common?”** On the bundled map the answer is B, batch B1 and observation r03. The comparison shows the nodes occupied by the two selections. Agno can consume the same links through its native MCP tools. [Agno example](examples/agno/README.md)

To continue a completed analysis, give a fresh local client an export-enabled selection link and ask **“Open these records as a new dataset, select compound A, and export its original assay rows.”** From the bundled N7 selection, the follow-up returns batch A1 with both the exact 10 nM measurement and the observation below 10 nM. The receiving run owns its map, selection and exports. A saved provenance record identifies the original selection and its checksum.

### MedChAImist, ChatGPT and Claude

MedChAImist can call ChemSpace from its existing **Settings → MCP servers** connection. Its chemist agent can inspect a region, save a selection and retrieve the original records. Local clients launch the ChemSpace MCP server with the operating-system user's permissions. Explorer operations need no ChemSpace API key or model-provider key. [Connect MedChAImist to ChemSpace](examples/medchaimist/README.md)

For hosted ChatGPT or Claude, a lab can expose one saved Explorer run over HTTPS and authorize an individual user through its existing OAuth provider. The app uses a read-only MCP endpoint to inspect the map and its evidence. Operators can verify the public connection details before sign-in with `chemspace-explorer check-connection --url RESOURCE_URL --issuer ISSUER_URL`. Local Codex and Claude Code plugins continue to launch directly from a subscription session. [Connect a hosted client](docs/testing/explorer-clients.md#http-access-for-incoming-clients)

For the full file import, map, save and export workflow, see the
[Explorer CLI guide](docs/getting-started/explorer.md).

### Check the small illustrative assay fixture

From a checkout with `uv`, open the bundled example and inspect its stereoisomer pair.

```bash
uv run --frozen cscopilot demo
uv run --frozen cscopilot demo --node N7
uv run --frozen cscopilot demo --node N7 --json
```

Each cell displays its count of original compounds. N7 contains two stereoisomers
and three synthetic assay observations, including both `= 10 nM` and `< 10 nM`.
This terminal fixture uses an illustrative frozen grid and runs offline after installation.
It needs no model key or database. JSON output includes the selected source rows
and the reasons for exclusions. Launch `cscopilot` on its own for the Agno chat.

MCP clients with resource support can read the same example using the existing
`cscopilot-mcp --profile bootstrap` server. Discover the map with
`resources/list` and its node template with `resources/templates/list`. Read
`cscopilot://examples/explorer-v1/nodes/N7` with `resources/read` to obtain
the same view as the CLI JSON output.


### Option 1: Docker (Recommended)

```bash
# Build containers
docker compose build

# Run (prompts for DEEPSEEK_API_KEY only when using the DeepSeek provider)
./docker-start.sh
```

Access the application at **http://localhost:8000**

To remove the docker-compose installation and rebuild it from scratch use:
```bash
docker compose down --volumes --remove-orphans --rmi all
```
WARNING! This would wipe all the previously generated assets on S3 and the previously run sessions of the chatbot.

See the [Docker guide](docs/getting-started/docker.md) for the full Docker deployment guide.

### Option 2: Local Installation

<details>
<summary><strong>Environment setup</strong></summary>

For file-based configuration, copy `.env.example` to `.env` in the project root:

Before the first local Chainlit run, generate a Chainlit auth secret and copy
the generated key into `.env` as `CHAINLIT_AUTH_SECRET`:

```bash
uv run chainlit create-secret
```

```bash
CHAINLIT_AUTH_SECRET=your-generated-key-here

# Required only for the default DeepSeek provider
DEEPSEEK_API_KEY=your-api-key-here

# Optional model overrides (otherwise .modelconf is used)
# MODEL_PROVIDER=deepseek
# MODEL_ID=deepseek-chat
# OLLAMA_HOST=http://localhost:11434

# Optional — S3/MinIO storage (set USE_S3=true only when you want remote storage)
USE_S3=false
# When enabled:
S3_ENDPOINT_URL=http://localhost:9000
MINIO_ACCESS_KEY=cs_copilot
MINIO_SECRET_KEY=chempwd123
ASSETS_BUCKET=chatbot-assets

# Optional — ChEMBL local MySQL (faster queries, offline use)
# Download dump: https://chembl.gitbook.io/chembl-interface-documentation/downloads
# CHEMBL_MYSQL_HOST=localhost
# CHEMBL_MYSQL_PORT=3306
# CHEMBL_MYSQL_USER=chembl
# CHEMBL_MYSQL_PASSWORD=
# CHEMBL_MYSQL_DATABASE=chembl_36
```

The repository also includes a tracked `.modelconf` file. Edit it if you want to switch from the default DeepSeek backend to a local Ollama model.

</details>

<details>
<summary><strong>Install dependencies</strong></summary>

```bash
uv sync --frozen
```

Retrosynthesis uses the optional SynPlanner 1.7.0 profile:

```bash
uv sync --frozen --extra retrosynthesis
```

Its published dependencies support Linux x86_64 and macOS ARM64, but currently
lack Linux ARM64 wheels. The core application runs without this extra.
When running with extras, use `uv run --no-sync` to retain the installed profile.
See the [installation guide](docs/getting-started/installation.md) for details.

</details>

<details>
<summary><strong>S3/MinIO setup (optional)</strong></summary>

```bash
# Run the interactive setup script
python scripts/setup_s3.py

# Or build and start the pinned MinIO source image manually
docker build -f Dockerfile.minio --target server -t cs_copilot-minio:local .
docker run -d --name minio \
  -p 9000:9000 -p 9001:9001 \
  -v /mnt/data:/data \
  -e MINIO_ROOT_USER=cs_copilot \
  -e MINIO_ROOT_PASSWORD=chempwd123 \
  cs_copilot-minio:local server /data --console-address ":9001"
```

If the container already exists: `docker start minio`

</details>

<details>
<summary><strong>Optional Chainlit Persistence</strong></summary>

Chainlit persistence is disabled by default in `chainlit.toml`. Only set up PostgreSQL if you plan to enable Chainlit persistence manually.

```bash
docker run --name chainlit-pg -p 5432:5432 -d \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_DB=chainlit \
  postgres:16

export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/chainlit"
```

If the container already exists: `docker start chainlit-pg`

</details>

## Usage

### Chainlit App

```bash
uv run chainlit run chainlit_app.py -w
```

Notes:
- The bundled `chainlit.toml` currently has `[persistence] enabled = false`.
- The default local login credentials are username `admin` and password `admin123`
  (defined in `chainlit_app.py`). Change these before exposing the app beyond
  local development.
- The app sets a per-thread title from your first message; you can rename it in the UI.

### Jupyter Notebook

An example workflow is available in `notebooks/cs_copilot.ipynb`.

### MCP server (optional)

An optional Model Context Protocol server lets external MCP clients
(Codex, Claude Code) drive cs_copilot toolkits, prompts, and session
artifacts directly — the external client is the reasoning engine; the Agno
multi-agent team is not invoked. The default Chainlit and CLI runtimes are
unaffected.

```bash
uv sync --extra mcp

# Preflight the remote HTTP path ChatGPT/tunnels will call
cscopilot-mcp-check

# Local stdio MCP clients (Codex, Claude Code)
cscopilot-mcp --profile gtm-analysis --session-id demo --workflow-slug gtm-density-landscape

# Remote MCP clients (ChatGPT apps, browser-hosted clients)
cscopilot-mcp-serve --profile gtm-analysis --session-id demo --workflow-slug gtm-density-landscape --host 127.0.0.1 --port 8000
# Add --allowed-host <your-host> when a reverse proxy preserves the public Host header.

# Optional bearer-token protection for HTTP clients/proxies that send Authorization
CS_COPILOT_MCP_AUTH_TOKEN=change-me cscopilot-mcp-serve --profile standard \
  --session-id demo --workflow-slug chembl-to-gtm-report \
  --host 127.0.0.1 --port 8000 --allowed-host <your-host>
```

For ChatGPT, expose the streamable HTTP endpoint (`/mcp`) through a reachable
HTTPS URL or an approved secure tunnel. If a proxy forwards public Host or
Origin headers, pass them with `--allowed-host` / `--allowed-origin`. The
server includes read-only
`search` / `fetch` tools for ChatGPT data-only/deep-research compatibility,
plus the full cs_copilot tool catalog for full MCP developer-mode clients. Tool
descriptors include MCP `readOnlyHint` annotations so ChatGPT can distinguish
pure lookup tools from state-changing cs_copilot workflows; network-capable
tools also advertise `openWorldHint` for approval policy. The selected
startup profile is a strict discovery/invocation boundary; narrower profiles
include `chembl-retrieval`, `gtm-analysis`, `chemoinformatics`, `reporting`,
`molecular-design`, `peptide-design`, `retrosynthesis`, and `robustness`.
By default, LLM-dependent MCP tool paths create `llm_*` tasks for the external
client to complete. Trusted private deployments can pass
`--llm-policy agno-model` to load only the configured Agno model for toolkit
LLM calls, without enabling the Agno team.

Example client configs ship under `examples/mcp/`
(`claude_code.json`, `codex.toml`, `codex_http.toml`, `chatgpt_remote.md`,
`codex_subscription_smoke.md`, `secure_mcp_tunnel.md`). See `docs/mcp.md`
for the full tool / prompt / resource catalog and the ChEMBL LLM-as-judge
gating contract.

The full Python wheel includes templates for both native plugins. `cscopilot setup` registers the selected clients using the current installation’s MCP server and workspace. The Explorer and orchestration skills call the shared scientific tools and workflow catalog. [Client setup](plugins/chemspace-copilot/README.md)

## Architecture

The agent registry contains nine factories: seven production team members, a
separate robustness evaluator, and a single-agent architecture-ablation
baseline. The Chainlit/CLI path uses the Agno coordinator as its reasoning
engine; in MCP mode, the external client supervises capability-filtered tools.

### Runtime Team

| Agent | Role |
|-------|------|
| **ChEMBL Downloader** | Downloads and filters bioactivity data from ChEMBL (REST API by default; optional [local MySQL backend](https://chembl.gitbook.io/chembl-interface-documentation/downloads)) |
| **GTM Agent** | Unified GTM operations: build, load, density analysis, activity landscapes, projection, and GTM sampling support |
| **Chemoinformatician** | Downstream chemoinformatics analysis including scaffold, similarity, clustering, and SAR workflows |
| **Report Generator** | Formats analysis results into reports and visual outputs |
| **Molecular Designer** | Small-molecule design via autoencoder and LLM engines, including standalone and GTM-guided modes |
| **Peptide Designer** | Peptide design via WAE and LLM engines, latent-space GTM workflows, and DBAASP-backed peptide activity landscapes |
| **SynPlanner** | Retrosynthetic planning and route visualization for target molecules |

### Separate Evaluation Agent

| Agent | Role |
|-------|------|
| **Robustness Evaluation** | Analyzes robustness test runs, score distributions, failures, and trends |

### Single-Agent Baseline

The `single_agent` factory combines the production tool surface into one flat
agent for controlled multi-agent-versus-single-agent robustness experiments. It
is not part of the production team.


Agents share within-session state via `session_state` and can persist bounded
conversation history in SQLite. Cross-session user and agentic memories are
disabled. The default Chainlit and CLI team uses structured but process-local
ad-hoc handoffs. When a v2 `RunContext` is supplied—or an MCP client drives the
v2 lifecycle—scientific run state is stored as replayable events and
checksummed artifacts through the unified S3/local storage abstraction. Strict
persisted task-DAG enforcement is currently the `chembl-to-gtm-report` MCP
pilot; other catalog workflows remain taskless/legacy.

For full architectural details, see the
[Architecture Overview](docs/architecture/overview.md) and
[Skills and Workflows](docs/architecture/catalogs.md).

## License

This project is licensed under the [MIT License](LICENSE).

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Ensure code passes `pre-commit run --all-files`
4. Submit a pull request

See the [Contributing Guide](https://laboratoire-de-chemoinformatique.github.io/chemspacecopilot/contributing/) for code style conventions and detailed guidelines.
