"""MCP-specific GTM facade helpers."""

from __future__ import annotations

from typing import Any, List, Optional

from cs_copilot.tools.chemography import gtm_operations


class GTMMCPFacade:
    """Small MCP-only wrappers around GTM operations not exposed by GTMToolkit."""

    def save_density_plot(
        self,
        dataset_file: str,
        gtm_model_file: Optional[str] = None,
        mark_nodes: Optional[List[int]] = None,
        use_default: bool = False,
        descriptor_type: Optional[str] = None,
        agent: Any | None = None,
        requested_k: int = 10,
    ) -> str:
        """Generate and save a GTM density landscape with projected compound points."""

        resolved_model = gtm_operations.resolve_gtm_model_path(
            gtm_model_file,
            agent=agent,
            use_default=use_default,
        )
        return gtm_operations.save_gtm_plot(
            dataset_file,
            resolved_model,
            mark_nodes=mark_nodes,
            requested_k=requested_k,
            descriptor_type=descriptor_type,
            agent=agent,
        )

    def project_explorer_dataset(
        self, dataset_ref: str, model_ref: str, *, agent: Any = None
    ) -> dict:
        """Project a registered Explorer registry with a verified, server-fitted Morgan GTM."""
        from cs_copilot.execution.tracing import current_tool_span_id
        from cs_copilot.explorer.artifacts import explorer_registration
        from cs_copilot.tools.chemography.explorer_projection import project_registered_dataset

        run = getattr(agent, "run_context", None)
        if run is None:
            raise ValueError("A current workflow run is required")
        with explorer_registration(
            tool_name="gtm_project_explorer_dataset",
            task_id=agent.session_state.get("active_task_id"),
            span_id=current_tool_span_id(),
        ):
            return project_registered_dataset(run, dataset_ref, model_ref, agent=agent)
