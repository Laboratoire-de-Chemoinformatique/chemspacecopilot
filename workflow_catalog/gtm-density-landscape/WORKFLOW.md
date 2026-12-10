---
name: gtm-density-landscape
description: Build or reuse a GTM map, create density landscapes, inspect compound distributions, and prepare report-ready density outputs.
metadata:
  title: GTM density landscape
  status: stable
  version: 3.0.0
  depends_on: []
  profiles:
    - gtm-analysis
  permissions:
    - network:read
    - compute:execute
    - artifact:read
    - artifact:write
  input_artifacts:
    - name: clean_dataset_path
      kind: dataset
      required: true
    - name: gtm_model_path
      kind: model
      required: false
  output_artifacts:
    - name: gtm_plan
      kind: task-plan
      required: true
    - name: gtm_model_path
      kind: model
      required: false
    - name: projected_dataset_path
      kind: dataset
      required: false
    - name: density_matrix_path
      kind: analysis-table
      required: false
    - name: density_plot_path
      kind: visualization
      required: true
  tasks:
    - id: density-preflight
      role: gtm_agent
      profile: gtm-analysis
      depends_on: []
      required_tools:
        - chemspace_plan_analysis
      input_artifacts:
        - clean_dataset_path
        - gtm_model_path
      output_artifacts:
        - gtm_plan
      acceptance_criteria:
        - The plan identifies the dataset source and records a projection or build intent.
    - id: density-landscape
      role: gtm_agent
      profile: gtm-analysis
      depends_on:
        - density-preflight
      required_tools:
        - gtm_save_density_plot
      input_artifacts:
        - clean_dataset_path
        - gtm_model_path
        - gtm_plan
      output_artifacts:
        - density_plot_path
        - density_matrix_path
        - gtm_model_path
        - projected_dataset_path
      acceptance_criteria:
        - A registered density figure is available for the planned dataset and map mode.
        - When fitting a new map, save the fitted model and projected dataset for reuse.
  tags:
    - gtm
    - density-landscape
    - compound-distribution
  keywords:
    - gtm
    - density
    - density map
    - density landscape
    - compound distribution
    - densest nodes
  preflight_tools:
    - chemspace_plan_analysis
  required_tools:
    - gtm_save_density_plot
  optional_tools:
    - gtm_get_density_summary
    - gtm_optimization
    - gtm_save_model_and_data
    - gtm_load_density_matrix
    - gtm_load_model_only
    - gtm_load_and_prep_data
    - gtm_sample_dense_nodes
    - gtm_project_data
    - report_save_rich
  recommended_prompt: gtm_agent
---

# GTM Density Landscape

Use this workflow for density maps, compound-distribution inspection, dense-node sampling, and report-ready GTM density artifacts.

1. Register the source CSV as `clean_dataset_path`. If reusing a specific model, bind an eligible trusted model as `gtm_model_path`. Run `chemspace_plan_analysis` with the dataset source and `density_landscape`, plus `gtm_projection` for a precomputed map or `gtm_build` for a refit. Address any returned clarification questions before proceeding.
2. Resolve the active clean dataset from session memory or an explicit path.
3. Respect map mode: project onto the default map unless the user explicitly asks to build/train a new map; otherwise use session-local GTM behavior.
4. Reuse a suitable loaded GTM with `gtm_load_model_only` / `gtm_load_and_prep_data`, or build a new map with `gtm_optimization` followed by `gtm_save_model_and_data`.
5. For new datasets on an existing model, use `gtm_project_data`.
6. Create the figure with `gtm_save_density_plot`. Its node CSV is registered as `density_matrix_path` and contains the aggregate density at each map node. `gtm_load_density_matrix` also provides a text preview.
7. Inspect `gtm_get_density_summary` and sample dense nodes with `gtm_sample_dense_nodes` only when requested.
8. Reference the registered density figures in a separate reporting workflow when a report is requested. Completion requires the plan and a figure. Precomputed-map runs need no new model. After a refit, call `workflow_complete_run` with `required_artifact_types=["gtm_model_path", "projected_dataset_path"]` to enforce both additional outputs. The client must supply this mode-specific check because the runtime does not derive conditional requirements from the preflight intent.
