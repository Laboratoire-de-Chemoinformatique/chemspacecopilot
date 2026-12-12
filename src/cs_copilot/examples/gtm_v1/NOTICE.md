# NCI reference map and ChEMBL projection

The NCI sample comes from RDKit 2025.09.4, Data/NCI/first_5K.smi. The registry uses the source identifiers with an NCI- prefix. We retained the first 1,024 single-component molecules containing 8–36 heavy atoms from C, N, O, F, P, S, Cl, Br and I.

The human EGFR records are adapted from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/), released 1 May 2026, under [Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/). The ChEMBL subset and derived data are supplied under the same license. These data are separate from the application code license.

We used two 1,000-row activity pages for CHEMBL203 and standard type IC50, at offsets 0 and 1000. The exact query and checksums are in fit.json. We retained qualified positive standardized nM records for single-protein binding assays without a reported variant mutation, data validity flag or potential duplicate flag. The registry contains one canonical SMILES per ChEMBL molecule ID. The assay table retains activity, assay and document IDs, standard relations, standardized values, reported values and units. Library labels in batch_id identify source collections. The sample has no information about physical batches.

The fit used only the NCI structures. The public projection contains posterior densities and maximum-responsibility node assignments for both libraries. See scripts/build_gtm_example.py for the selection rules and refit procedure. Node co-occupancy does not establish activity or applicability of the reference model.
