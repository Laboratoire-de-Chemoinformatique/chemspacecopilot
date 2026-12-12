---
name: dataset-normalization
description: Load uploaded or session tabular data, normalize it for analysis, and prepare it for GTM or reporting.
metadata:
  title: Dataset normalization
  status: stable
  version: 3.0.0
  depends_on: []
  profiles:
    - chemoinformatics
  permissions:
    - compute:execute
    - artifact:read
    - artifact:write
  input_artifacts:
    - name: source_dataset
      kind: dataset
      required: true
  output_artifacts:
    - name: clean_dataset_path
      kind: dataset
      required: true
    - name: standardization_report_path
      kind: report
      required: true
    - name: descriptor_parquet_path
      kind: descriptor-table
      required: false
  tasks:
    - id: normalize-dataset
      role: chemoinformatician
      profile: chemoinformatics
      depends_on: []
      required_tools:
        - pandas_normalize_for_analysis
      input_artifacts:
        - source_dataset
      output_artifacts:
        - clean_dataset_path
        - standardization_report_path
        - descriptor_parquet_path
      acceptance_criteria:
        - The registered source dataset is linked to the clean CSV and the standardization report.
        - The report accounts for filtering and aggregation applied to the source rows.
  tags:
    - dataset
    - pandas
    - normalization
  keywords:
    - normalize
    - normalise
    - standardize dataset
    - uploaded
    - normalization
  required_tools:
    - pandas_normalize_for_analysis
  optional_tools:
    - pandas_load_dataframe_from_session
    - pandas_create_dataframe
    - pandas_run_operation
    - session_list_loadable_session_data
    - session_summarize_session_memory
  recommended_prompt: chemoinformatician_agent
---

# Dataset Normalization

Use this workflow when uploaded or session-resident tabular data must be prepared for analysis.

1. Register the source table in the run as `source_dataset`. Inspect session data with `session_list_loadable_session_data` or summarize memory.
2. Load an existing session artifact with `pandas_load_dataframe_from_session`, or create a DataFrame with `pandas_create_dataframe`.
3. Use `pandas_run_operation` for lightweight cleanup when needed.
4. Normalize columns and activity fields with `pandas_normalize_for_analysis`.
5. Hand off the verified clean CSV and standardization report. The optional descriptor Parquet can accompany them. The DataFrame name returned by the tool is a process-local convenience and expires on restart.
