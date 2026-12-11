"""Version-one, run-scoped working memory reconstructed from workflow events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from cs_copilot.storage import validate_identifier

PROPERTIES_SLOT_PREFIX = "mol_properties/"


def empty_working_set() -> dict:
    return {"version": 1, "revision": 0, "aliases": {}, "current": {}, "pending": {}}


def artifact_id_for_ref(ref: str, run_id: str) -> str:
    prefix = f"cscopilot://runs/{run_id}/artifacts/"
    if not isinstance(ref, str) or not ref.startswith(prefix):
        raise ValueError("Working-set references must be canonical URIs in this run")
    identifier = ref[len(prefix) :]
    if validate_identifier(identifier, field="artifact_id") != identifier:
        raise ValueError("Non-canonical working-set artifact reference")
    return identifier


def apply_working_set_update(run: Any, payload: Mapping, sequence: int) -> None:
    """Validate and apply one patch against the state at this exact ledger position."""
    sections = ("aliases", "current", "pending")
    if (
        type(payload.get("version")) is not int
        or payload["version"] != 1
        or payload.get("scope") != "run"
    ):
        raise ValueError("Unsupported working-set version or scope")
    if set(payload) - {"version", "scope", *sections}:
        raise ValueError("Unrecognized working-set fields")
    if not any(payload.get(section) for section in sections):
        raise ValueError("Empty working-set patch")
    for section in sections:
        changes = payload.get(section, {})
        if not isinstance(changes, Mapping):
            raise ValueError(f"Working-set {section} must be a mapping")
        target = run.working_set[section]
        for key, value in changes.items():
            if not isinstance(key, str) or not key or key != key.strip() or len(key) > 256:
                raise ValueError(
                    "Working-set keys must be non-empty, trimmed names up to 256 characters"
                )
            if value is None:
                target.pop(key, None)
                continue
            if section == "pending":
                if not isinstance(value, Mapping):
                    raise ValueError("A pending decision must contain a JSON object")
                if value.get("kind") == "external_llm_task":
                    task = value.get("task")
                    if (
                        not isinstance(task, Mapping)
                        or task.get("task_id") != key
                        or task.get("status") != "pending"
                        or not isinstance(task.get("prompt_text"), str)
                        or not isinstance(task.get("task_type"), str)
                    ):
                        raise ValueError("Invalid pending external LLM task")
                target[key] = json.loads(json.dumps(value, allow_nan=False))
                continue
            refs = value if section == "aliases" else [value]
            if not isinstance(refs, (list, tuple)) or not refs:
                raise ValueError("An alias requires one or more artifact references")
            for ref in refs:
                artifact_id = artifact_id_for_ref(ref, run.run_id)
                if artifact_id not in run.artifacts:
                    raise ValueError(f"Working-set reference is unregistered: {artifact_id!r}")
            target[key] = list(dict.fromkeys(refs)) if section == "aliases" else value
    run.working_set["revision"] = sequence


def reference_matches(run: Any, name: str) -> list[str]:
    if name.startswith("cscopilot://"):
        identifier = artifact_id_for_ref(name, run.run_id)
        return [name] if identifier in run.artifacts else []
    matches = []
    lookup = name.strip().casefold()
    for key, value in run.working_set["current"].items():
        if key.casefold() == lookup:
            matches.append(value)
    for key, values in run.working_set["aliases"].items():
        if key.casefold() == lookup:
            matches.extend(values)
    return sorted(set(matches))


def session_projection(working_set: Mapping) -> dict:
    """Keep task prompts and bulk alias lists out of Agno's shared prompt context."""
    # Per-selection result pointers remain available through Explorer; keep the
    # conversational context focused on the active dataset, map and selection.
    current = {
        k: v for k, v in working_set["current"].items() if not k.startswith(PROPERTIES_SLOT_PREFIX)
    }
    return {
        "version": working_set["version"],
        "revision": working_set["revision"],
        "current": {key: current[key] for key in sorted(current)[:20]},
        "current_count": len(current),
        "aliases": sorted(working_set["aliases"])[:20],
        "alias_count": len(working_set["aliases"]),
        "pending": sorted(working_set["pending"])[:20],
        "pending_count": len(working_set["pending"]),
    }
