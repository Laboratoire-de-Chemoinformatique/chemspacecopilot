# Explorer reference dataset v1

The example contains locally authored structure records and synthetic measurements.
The grid assignments are illustrative. They were chosen to exercise selection and
source-record retrieval. Its coordinates do not represent a fitted GTM model.

| File | Fields and interpretation |
|---|---|
| registry.csv | One original source record per compound, with its batch ID and original isomeric SMILES. D deliberately contains invalid structure text. |
| structures.sdf | The three valid structures with original stereochemistry and the SD properties compound_id, batch_id and series_tag. |
| assays.csv | One row per observation. observation_id identifies the measurement, compound_id and batch_id link the original registry entry, and assay_id and endpoint identify the assay. Interpret relation, value and unit together. Values are stored as supplied. |
| projection.json | Byte digests of the three inputs, full grid, compound-to-node assignments and exclusions. The grid is indexed as grid[y][x], with x increasing rightwards and y upwards. D and its observation r05 remain in the source files. |

N7 at (1, 2) contains both stereoisomers. A has two observations from the same
batch, including a bounded measurement. N3 at (0, 1) contains C. The remaining
nodes are empty. Changing any source file requires a matching projection.
