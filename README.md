# sctools

Single-cell RNA-seq analysis utilities built on top of [Scanpy](https://scanpy.readthedocs.io/) and [AnnData](https://anndata.readthedocs.io/).

> ***IMPORTANT: STILL IN DEVELOPMENT!***

## Installation

```bash
pip install -e .
```

## Modules

### `sctools.io` — Data loading

| Function | Description |
|---|---|
| `LoadSample` | Load a single sample (MTX or Cell Ranger H5) into AnnData |
| `LoadSamples` | Load multiple samples and concatenate |
| `CatAdata` | Concatenate a dict or list of AnnData objects |

### `sctools.provenance`: Which sctools code produced each step

| Function | Description |
|---|---|
| `GetSctoolsProvenance` | Dict with sctools version, git commit, `dirty` flag (uncommitted changes in the `sctools/` package folder), UTC time, Python version, environment (conda / virtualenv) and Python executable |
| `SetCurrentProvenance` | Store only the current dict in `adata.uns["sctools_provenance"]`, replacing any older one. Warns on uncommitted changes. Use in the notebook that made `adata`, right before saving |
| `SetProvenance` | Store that dict in `adata.uns["provenance"][step]`. Keeps other steps, warns on uncommitted changes and on overwrite. Survives `write_h5ad` |

```python
from sctools.provenance import SetCurrentProvenance

SetCurrentProvenance(adata)   # right before saving
adata.write_h5ad("05.annotated.h5ad")
```

### `sctools.qc` — Quality control

**Ambient RNA correction**

| Function | Description |
|---|---|
| `AmbientRNA` | Correct ambient RNA contamination with SoupX |

**Doublet detection**

| Function | Description |
|---|---|
| `ScoreDoublets` | Score cells as potential doublets with Scrublet |
| `PlotScrubletScores` | Plot doublet score distribution |
| `CallDoublets` | Label cells as doublets based on a threshold |
| `FilterDoublets` | Remove doublets from AnnData |

**QC metrics and filtering**

| Function | Description |
|---|---|
| `CalculateQcMetrics` | Calculate QC metrics (MT, ribo, Hb genes) |
| `QCmetric` | Alias for `CalculateQcMetrics` |
| `EvaluateQcThresholds` | Evaluate combinations of QC thresholds (absolute or MADs) |
| `FilterQcCells` | Filter cells based on QC thresholds |
| `QcSummaryTable` | Build a per-sample summary table comparing before/after filtering |

**QC plots**

| Function | Description |
|---|---|
| `PlotQCViolinsGrid` | Violin plots of QC metrics per sample |
| `PlotQcHeatmap` | Heatmap of cells removed per threshold combination (single sample) |
| `PlotQcThresholdsGrid` | Grid of heatmaps across multiple samples |
| `PlotQcBoxplots` | Boxplots comparing a metric before and after filtering |

### `sctools.plots` — Generic plots

| Function | Description |
|---|---|
| `PlotHeatmap` | Generic heatmap with optional cell annotations |
| `PlotSignificanceHeatmap` | Generic value+significance heatmap from a long-format table (color by a value column, "*" by a p-value/padj column, optional `restrict_to_significant` row filter, optional category sidebar) |
| `PlotSampleComposition` | Stacked bars with the fraction of each cell type per sample/condition (optional pooled "All" bar, percentages inside/outside, horizontal), returns `(fig, ax)` |

### `sctools.preprocessing` — Normalization, HVG, PCA, kNN

| Function | Description |
|---|---|
| `NormalizeHvgPcaKnn` | Normalize, log1p, select per-batch HVGs, PCA, kNN graph, UMAP (pre-integration baseline) |
| `CheckNormalizedLayer` | Validate that a matrix is non-negative (normalized/log-transformed, not scaled) |

### `sctools.alra` — Zero-preserving imputation (requires R)

| Function | Description |
|---|---|
| `RunAlraOnAnnData` | Run the official R `ALRA` package (`choose_k()` + `alra()`) via rpy2 |

### `sctools.annotation` — Marker-based cell-type scoring (AUCell requires `decoupler`)

| Function | Description |
|---|---|
| `MarkerInData` | Keep marker genes present in the data (case-insensitive, returns the data spelling, e.g. `H2-ab1` -> `H2-Ab1`) |
| `RankGenesByCluster` | Top Wilcoxon marker genes per cluster (optional prefix-based mt/ribo/hb filter, optional `specific_markers` via `sc.tl.filter_rank_genes_groups`) + z-scored mean expression per cluster |
| `MeanExpressionByCluster` | Mean expression per cluster of any gene list or marker dict (`sc.get.aggregate`), optional per-gene z-score across clusters (`sc.pp.scale`). Used by `RankGenesByCluster` |
| `PlotTopDegsHeatmap` | Heatmap of the z-scored top genes per cluster, returns `(fig, ax)` (`PlotTopDEGsHeatmap` kept as alias) |
| `CalculateModuleScores` | Per-signature module score (`sc.tl.score_genes`). Sets with no valid gene -> NaN. Optional sqrt(n_genes) division (`normalize_by_sqrt_n`, off by default) |
| `PlotModuleScoresUMAPs` | Embedding grid (UMAP by default, `basis=`) of module scores, diverging color scale centered at 0 |
| `CalculateAUCellWithDecoupler` | Per-signature AUCell score (`decoupler.mt.aucell`), in [0, 1]. Sets not scored -> NaN. Optional sqrt(n_genes) division (`normalize_by_sqrt_n`, off by default) |
| `PlotAUCellUMAPs` | Embedding grid (UMAP by default, `basis=`) of AUCell scores, sequential color scale from 0 |
| `ScoreCellCycle` | S/G2M scores + phase (`sc.tl.score_genes_cell_cycle`), genes read from a CSV (`phase` = S/G2M + gene column), optional UMAPs. Evidence to split proliferating precursors from post-mitotic cells |
| `AssignLabelsFromScores` | Cluster x signature table (median score) + per-cluster `top1`/`top2`/`margin`/`purity`/`suggested_label` ("ambiguous" below `min_purity`), and `frac_cycling` if `phase` exists |
| `PlotFinalAnnotation` | Map {cluster: label} into an ordered `adata.obs` column, then UMAPs (clusters vs labels) + marker dotplot. Warns about clusters left without a label (NaN) |

### `sctools.integration` — Batch integration, clustering, benchmarking

| Function | Description |
|---|---|
| `RunSeuratAnchors` | Seurat CCA anchor integration (via rpy2/R) |
| `PlotUmap` | Save a UMAP plot to disk for a given representation |
| `ApplyIntegrationMethods` | Apply BBKNN / Seurat / Scanorama / Harmony / scVI, return one AnnData per method |
| `Clustering` | Leiden clustering at multiple resolutions + UMAP plots |
| `RunIntegration` | Full single-method pipeline: `NormalizeHvgPcaKnn` -> integration -> clustering |
| `AttachHvgResultsToFullAdata` | Attach HVG-based embeddings/clusters back onto the full (all-genes) AnnData |
| `RemoveClustersFromOriginal` | Flag clusters in an integrated AnnData, log via `UpdateCellsToRemove`, reload + filter the pristine original |
| `UpdateCellsToRemove` | Log + accumulate low-quality clusters to remove across iterative curation passes |
| `RunScibMetricsWithLeiden` | scIB metrics (PCR_batch, iLISI, hvg_score, cell_cycle, silhouette) using Leiden as proxy labels |
| `BuildCombinationsDictAndParamsDf` | Build a flavor x n_top_genes x n_pcs grid for benchmarking |
| `RunIntegrationTests` | Run the full grid: preprocess, integrate, score each combination with scIB |

### `sctools.degs` — Pseudobulk DE (PyDESeq2)

| Function | Description |
|---|---|
| `Pseudobulking` | Aggregate counts per (celltype, sample) with `decoupler` |
| `PseudoPCA` | Optional QC/exploration PCA on pseudobulk profiles -- never required for DEGs, never modifies raw counts |
| `PseudoFeatSelection` | Per-celltype gene filtering before DE (`decoupler` filter_by_expr/filter_by_prop) |
| `PseudoDESeq2` | Run a DESeq2 contrast on raw pseudobulk counts for one celltype (PyDESeq2), with a minimum-replicates check |
| `VolcanoGridByGroup` | Volcano plot grid, one panel per celltype/group |
| `RunWilcoxonByCelltype` | Single-cell Wilcoxon DE per celltype (scanpy) on a log1p layer, with a Seurat-like `min_pct` gene filter. Cells are replicates, so use it for exploration. Same output columns as `PseudoDESeq2`/`RunMAST` |

### `sctools.functionalanalysis` — Feature-set / pathway activity (decoupler ULM)

| Function | Description |
|---|---|
| `PrepareULMInput` | Rebuild one celltype's ULM input (1-row stat table) from a long-format DE table -- for when DEGs and functional analysis run in separate notebooks and `PseudoDESeq2`'s `data` isn't in memory anymore |
| `RunULM` | Run ULM (`decoupler.mt.ulm`) for ONE input (one celltype's `PseudoDESeq2` data, or a whole AnnData) against any network (hallmark, progeny, collectri, ...), + optional barplot (pass `ax=` to draw into a shared grid) -- loop over celltypes yourself |
| `MeltActsPadjToLong` | Combine several celltypes' stored acts/padj tables (dict or `pdata.uns`) into one tidy long-format table -- feed straight into `sctools.plots.PlotSignificanceHeatmap` |
| `BuildSignificantFeatureTable` | Long-format table restricted to significant hits, + category/direction columns (optional category dict with prefix stripping, e.g. `"HALLMARK_"`) |
| `SummarizeFeatureCategories` | Per-celltype/category summary (counts, mean score, dominant direction) |
| `RunOra` | Over-representation analysis (hypergeometric + BH) of ONE gene list, offline, on any net (e.g. `LoadMSigDBCollection("go.bp")`). `background` is required: use the tested genes |
| `OraGeneTermTables` | Gene-to-term table and gene x term 0/1 matrix of the significant `RunOra` terms (e.g. for Cytoscape) |
| `PlotOraBarplot` | Bar plot of significant `RunOra` terms: length = n genes, color = -log10(padj), gene names inside the bars |

### `sctools.functionalanalysis` — Gene profile correlation (target gene vs all genes, across stages)

| Function | Description |
|---|---|
| `SummarizePseudobulkExpression` | log2(CPM+1) + per-sample/gene profile z-score for one or more genes across an ordered stage axis (e.g. maturation) |
| `PlotPseudobulkExpression` | Mean +/- SD profile plot (expression or z-score) per condition, with individual sample points |
| `CalculateGeneProfileCorrelations` | Correlate one target gene's stage profile against every other gene, per sample, combined per condition (Fisher z) -- returns an analytic p-value, a permutation p-value, and a per-condition BH-adjusted `padj` |
| `CalculateGeneCellCorrelations` | Same question, computed from single-cell `adata` instead of pseudobulk `pdata`: correlates using individual cells (all stages mixed) rather than one point per stage. Complement/robustness check for `CalculateGeneProfileCorrelations`, same output schema |
| `SelectTopCorrelatedGenes` | Filter/rank a `CalculateGeneProfileCorrelations`/`CalculateGeneCellCorrelations` `correlation_table` for one condition (strongest \|rho\|, optionally requiring direction-consistency across samples and/or a `padj` cutoff) |

### `sctools.networks` — Prior-knowledge network filtering (OmniPath)

| Function | Description |
|---|---|
| `FilterKnowledgeNetworks` | Filter PPI/TRI edges (OmniPath) to a source gene list x target gene list; same list on both sides for a self-correlated gene network, different lists for directional filtering (e.g. TFs -> DEGs). Returns `source_genesymbol`, `target_genesymbol`, `effect` (stimulation/inhibition/stim-inhib/undefined), `interaction_type` (ppi/tri) |

### `sctools.scenic` — Gene regulatory networks / regulon activity (pySCENIC CLI wrapper)

> Requires an environment with a working `pyscenic` CLI + numpy<1.24 (pySCENIC 0.12.1 uses removed numpy aliases) -- a `scenic_env` conda/Jupyter kernel with numpy==1.23.5 is known to work. `RunScenicGrn`/`RunScenicCtx`/`RunScenicAucell` accept a `pyscenic_path` override.

| Function | Description |
|---|---|
| `DownloadScenicResources` | Download the TF list, cisTarget ranking databases (promoter-proximal + extended), and motif annotations for mouse/human (skips files already present) |
| `ValidateScenicResources` | Sanity-check the download: file existence, TF list readability, and TF/ranking-database gene overlap per database |
| `PrepareScenicInput` | Build the SCENIC input `AnnData` from a raw-count layer: cell/sample selection, SCENIC's per-gene detection + total-count filter, never mutates the input |
| `ExportScenicLoom` | Export a prepared `AnnData` to `.loom` (transposed to genes x cells) for the pySCENIC CLI |
| `RunScenicGrn` | Run `pyscenic grn` (GRNBoost2): candidate TF-target associations from expression alone |
| `CheckScenicGrn` | Read/validate a GRNBoost2 adjacency table (columns, missing/negative/duplicated values) and print a summary |
| `RunScenicCtx` | Run `pyscenic ctx` (cisTarget): prune GRNBoost2 modules to those with motif-enrichment support -> `regulons.csv` |
| `RunScenicAucell` | Run `pyscenic aucell`: per-cell regulon activity score from each cell's gene-expression ranking |
| `ReadScenicAucell` | Read the cells x regulons AUCell matrix from the output loom, without touching any `AnnData` |
| `ImportScenicAucell` | Import that matrix into `adata.obsm[key]` (aligned/checked against `adata.obs_names`) + regulon names into `adata.uns["scenic_regulons"]` |
| `SummarizeScenicActivity` | Per-sample (optionally per condition/celltype/...) mean or median of cell-level AUCell scores -- not pseudobulk, a summary of an already per-cell score |
| `PlotScenicActivity` | Sample-level jittered scatter + mean/SD per condition, for one regulon (descriptive, no statistical test) |
| `RunRepeatedScenic` | Re-run GRNBoost2+cisTarget N times with different seeds, one `runs/run_NNN/` folder each -- GRNBoost2 is stochastic, single runs aren't trusted alone |
| `BuildScenicConsensus` | Consensus regulons/targets across repeated runs (Garner et al. 2023): keep regulons/targets recurring in >80% of runs, regulons need >=5 high-confidence targets |
| `ExportConsensusRegulons` | Export consensus targets to GMT, for a single final `RunScenicAucell` run using only high-confidence regulons |
| `CalculateScenicRSS` | Regulon Specificity Score per celltype x regulon, via pySCENIC's own `regulon_specificity_scores` |
| `PlotScenicRSSHeatmap` | Heatmap of top-N regulons per celltype by RSS, built on `sctools.plots.PlotSignificanceHeatmap` (a rank flag stands in for the p-value: "*" = actually top-N for that specific celltype) |
| `CalculateScenicRSSByCondition` | `CalculateScenicRSS` run separately per value of an `adata.obs` condition column (e.g. WT/KO), returns `{condition: rss_dataframe}` |
| `PlotScenicRSSByConditionHeatmap` | Two-condition companion to `PlotScenicRSSHeatmap`: columns are `{celltype} {condition}` pairs (e.g. "G0 WT", "G0 KO", "G1 WT", ...) with a black separator per celltype, same top-N "*" convention. Built on the shared `_PlotByConditionHeatmap` renderer |
| `CalculateScenicActivityDifference` | Difference in mean continuous AUCell activity between two conditions per celltype x regulon, from sample-level `SummarizeScenicActivity` summaries (descriptive only, no test) |
| `SelectTopScenicActivityDifferences` | Regulons with the largest `\|auc_difference\|` per celltype |
| `PlotScenicActivityDifferenceHeatmap` | Continuous-AUCell analog of `PlotScenicRSSByConditionHeatmap`: same `{celltype} {condition}` layout and shared renderer, row z-scored for display since raw AUCell differs in magnitude between regulons. Default annotation is "*" for a top-difference regulon; `annotate_values=True` labels cells with the raw mean AUCell number instead (`annotate_top_only` restricts that to the selected cells) |
| `PlotScenicActivityByConditionHeatmap` | Raw-mean-AUCell analog of `PlotScenicRSSByConditionHeatmap`: top-N regulons picked independently per `{celltype} {condition}` column (not once per celltype like `PlotScenicActivityDifferenceHeatmap`), no row scaling, cells labeled with the AUCell value |
| `PlotScenicAucellByConditionHeatmap` | No-pipeline version of `PlotScenicActivityByConditionHeatmap`: goes straight from `adata.obsm[auc_key]` (pooling every cell per celltype x condition, no `SummarizeScenicActivity`/`CalculateScenicActivityDifference` step first) |
| `CalculateScenicStageVariation` | How much each regulon's mean AUCell activity varies across celltypes/stages, separately per condition (`stage_sd`, `stage_range`) -- complements `CalculateScenicActivityDifference`'s across-condition comparison with a within-condition, across-stage one |
| `SelectTopScenicStageVariation` | Most stage-variable regulons per condition, unioned across conditions |
| `PlotScenicActivityAcrossStages` | Line plot of one regulon's mean AUCell activity across ordered celltypes/stages: individual biological samples plus each condition's mean overlaid, no smoothing or test |
| `BuildReactorInputTables` | Binarizes AUCell (pySCENIC's own per-regulon `binarize()`) and builds REACTOR's three required input tables (RBM, clustering, study design) from `adata.obs` + the AUCell matrix, in one step |
| `RunReactorProcessData` | rpy2 bridge to `REACTOR::processData()`: percent of cells with each regulon active, per (sample, celltype) |
| `RunReactorDifferentialActivityROTS` | rpy2 bridge to `REACTOR::differentialActivityAnalysis()` (ROTS); derives the positional `groups` vector from a `{sample: condition}` mapping instead of requiring it hand-built in column order |

### `sctools.hdwgcna`: Co-expression networks (py_hdWGCNA)

> Requires `py_hdWGCNA` (tested 0.1.0, needs R for the dynamic tree cut), `gseapy` for enrichment and `seaborn` for the dot plot. Tested in the `scRNA_NEW_signaling_py311` env. Read the "Design notes" in the module docstring before changing a default (counts layer, Pearson vs bicor, Harmony, enrichment background).

| Function | Description |
|---|---|
| `GetWgcnaPackageVersions` | Versions of py_hdWGCNA, gseapy, scanpy and anndata, to print at the top of a notebook |
| `SummarizeWgcnaInput` | Cells per group x sample and the condition of each sample (check before choosing `min_cells`); optional `group_order` |
| `PrepareWgcnaInput` | Check obs columns, counts layer and embedding; optionally remove groups (e.g. a rare stage); copy the chosen counts (e.g. SoupX `QC_filtered`) to `layers['counts']`, the only layer py_hdWGCNA reads |
| `SelectWgcnaGenes` | Genes detected in >= `fraction` of cells (hdWGCNA tutorial: 0.05) |
| `BuildWgcnaMetacells` | Metacells per group (e.g. stage x sample), checks `max_shared < k`. Not reproducible: py_hdWGCNA has no seed |
| `SummarizeWgcnaMetacells` | Cells and metacells per group (0 metacells = skipped by `min_cells`) |
| `SetWgcnaExpression` | Metacell expression matrix of the chosen groups, warns about groups without metacells |
| `CheckBicorMad` | Number of genes with MAD = 0 and median MAD: tells if bicor is safe (py_hdWGCNA replaces MAD = 0 by 1, R falls back to Pearson) |
| `TestWgcnaSoftPowers` | Scale-free fit per soft power; the correlation method is saved and reused by the network |
| `SelectWgcnaSoftPower` | Lowest power with `SFT.R.sq >= r2_cutoff` AND `slope < 0` (py_hdWGCNA stores R2 without sign) |
| `PlotWgcnaSoftPowers` | Scale-free fit and connectivity plots per power (wrapper of `plot_soft_powers`) |
| `BuildWgcnaNetwork` | Network (`network_type` reused from `TestWgcnaSoftPowers`, error if different), TOM (`tom_type`), modules, merging; returns module sizes |
| `FlagSmallWgcnaModules` | Modules below the hdWGCNA default size (50), which exist only because of a smaller `min_module_size` |
| `PlotWgcnaDendrogram` | Gene tree (1 - TOM) with module colors (wrapper of `plot_dendrogram`) |
| `ComputeWgcnaEigengenes` | Module eigengenes per cell; `harmonize=False` by default (Harmony by sample removes part of the condition effect when condition is nested in sample) |
| `PlotWgcnaModuleFeatures` | Eigengenes on an embedding given as obsm key (e.g. `'X_umap'`), one panel per module (wrapper of `module_feature_plot`) |
| `ComputeWgcnaKme` | kME in the chosen cells: `sparse=True` (Pearson only, fast) or `sparse=False` (dense, allows bicor/spearman) |
| `PlotWgcnaKmes` | kME per module with the top hub names (wrapper of `plot_kmes`) |
| `GetWgcnaHubGenes` | Top genes per module by kME (wrapper of `get_hub_genes`) |
| `RunWgcnaEnrichr` | Enrichr ORA per module (top genes by kME; stops if `ComputeWgcnaKme` was not run), network genes as background by default, `organism` required |
| `SelectSignificantEnrichment` | Terms with adjusted p below a cutoff, sorted |
| `PlotWgcnaEnrichmentDotplot` | Dot plot of the top terms per module for one database, returns `(fig, ax)` |

## Typical QC workflow

```python
from sctools.io import LoadSample, CatAdata
from sctools.qc import (
    AmbientRNA, ScoreDoublets, CallDoublets, FilterDoublets,
    CalculateQcMetrics, EvaluateQcThresholds, FilterQcCells,
    PlotQCViolinsGrid, PlotQcThresholdsGrid, QcSummaryTable,
)

# 1. Load samples
adatas = {name: LoadSample(path, format="mtx", obs_meta={"sample": name})
          for name, path in sample_paths.items()}

# 2. Ambient RNA correction (SoupX)
adatas_soupx = {name: AmbientRNA(adata, raw_unfiltered) for name, adata in adatas.items()}

# 3. Doublet detection
for adata in adatas_soupx.values():
    ScoreDoublets(adata)
    CallDoublets(adata, threshold=0.25)

adatas_singlets = {name: FilterDoublets(adata)[0] for name, adata in adatas_soupx.items()}

# 4. QC metrics
for adata in adatas_singlets.values():
    CalculateQcMetrics(adata)

# 5. Evaluate thresholds
thresholds = {"n_genes_by_counts": {"min": [200, 500]}, "pct_counts_mt": {"max": [10, 15, 20]}}
summary_dfs = {name: EvaluateQcThresholds(adata, thresholds) for name, adata in adatas_singlets.items()}
PlotQcThresholdsGrid(summary_dfs, x="n_genes_by_counts_min", y="pct_counts_mt_max")

# 6. Filter
cutoffs = {"n_genes_by_counts": {"min": 200}, "pct_counts_mt": {"max": 15}}
adatas_filtered = {name: FilterQcCells(adata, cutoffs)[0] for name, adata in adatas_singlets.items()}

# 7. Summary table
QcSummaryTable(adatas_before=adatas_singlets, adatas_after=adatas_filtered, cutoffs=cutoffs)
```

## Typical pre-integration workflow

```python
from sctools.io import CatAdata
from sctools.preprocessing import NormalizeHvgPcaKnn

# 8. Concatenate filtered samples and build the pre-integration baseline embedding
adata = CatAdata(adatas_filtered)
adata = NormalizeHvgPcaKnn(adata, input_layer="QC_filtered", batch_key="sample",
                            plot_before_integration=True)
```

## Typical imputation workflow

```python
from sctools.alra import RunAlraOnAnnData

# 9. Impute dropouts for exploratory marker visualization (not for DE)
adata = RunAlraOnAnnData(adata, input_layer="QC_filtered_log1p", output_layer="alra")
```

## Typical integration workflow (single method, production run)

```python
from sctools.integration import RunIntegration, AttachHvgResultsToFullAdata

# 10. Preprocess + integrate with one method + Leiden-cluster the result
adata_run, adata_cl_hvg = RunIntegration(
    adata, method="harmony", out_dir="plots/umaps",
    flavor="cell_ranger", n_top_genes=1000, n_pcs=20, n_neighbors=15,
)

# 11. Carry the HVG-based embeddings/clusters back onto the full-gene object
adata_full = AttachHvgResultsToFullAdata(adata_run, adata_cl_hvg, method="harmony")
```

## Typical integration benchmarking workflow (grid search + scIB metrics)

```python
from sctools.integration import (
    BuildCombinationsDictAndParamsDf, RunIntegrationTests,
)

# 12. Build a flavor x n_top_genes x n_pcs grid
config = {
    "flavors": ("seurat", "seurat_v3", "cell_ranger"),
    "n_top_genes_list": (1000, 2000, 3000),
    "n_pcs_list": (20, 35, 50),
}
combinations_dict, params_df = BuildCombinationsDictAndParamsDf(config)

# 13. Run every combination through every integration method and score with scIB
# organism is required explicitly ("human" or "mouse") -- it is NOT inferred.
all_metrics_df, params_df = RunIntegrationTests(
    adata=adata,
    combinations_dict=combinations_dict,
    out_dir="results/benchmark",
    versao="04.1sx.scNeuAntib",
    batch_key="sample",
    input_layer="QC_filtered",
    counts_layer="counts",
    log_layer="QC_filtered_log1p",
    organism="mouse",
    methods=["seurat", "harmony", "scanorama", "bbknn", "scvi"],
)
```

## Typical annotation workflow (marker-based scoring)

```python
from sctools.annotation import (
    MarkerInData, RankGenesByCluster, PlotTopDegsHeatmap,
    CalculateModuleScores, PlotModuleScoresUMAPs,
    CalculateAUCellWithDecoupler, PlotAUCellUMAPs,
    ScoreCellCycle, AssignLabelsFromScores,
)

# 13b. Top marker genes per cluster (Wilcoxon, for ranking only) + heatmap
cluster_genes, scaled_df = RankGenesByCluster(
    adata, groupby="leiden_res1", layer="QC_filtered_log1p", filter_mt_ribo_hb=True,
    specific_markers=True,  # in-group >25% cells, out-group <50%, log2FC >1
)
PlotTopDegsHeatmap(scaled_df, title="Top 10 DEGs per cluster")

marker_genes_dic = {"Goblet": ["Muc2", "Tff3"], "Colonocyte": ["Slc26a3", "Car1"]}
marker_genes_dic = MarkerInData(marker_genes_dic, adata)

# 14. Module scores (sc.tl.score_genes) + UMAPs
adata = CalculateModuleScores(adata, marker_genes_dic, layer="QC_filtered_log1p")
PlotModuleScoresUMAPs(adata)  # basis="X_umap_harmony" to use another embedding

# 15. AUCell scores (decoupler) + UMAPs
adata = CalculateAUCellWithDecoupler(adata, marker_genes_dic, layer="QC_filtered_log1p")
PlotAUCellUMAPs(adata)

# 15b. Cell-cycle phase as extra evidence, then a suggested label per cluster
adata = ScoreCellCycle(adata, genes_csv="cell_cycle_genes_seurat_2019_human_mouse.csv", layer="QC_filtered_log1p")
cluster_scores, summary = AssignLabelsFromScores(adata, groupby="leiden_res1", prefix="score_")
summary  # top1, top2, margin, purity, suggested_label, frac_cycling
```

## Typical DEGs / hallmark activity workflow (pseudobulk PyDESeq2 + decoupler ULM)

```python
from sctools.degs import (
    Pseudobulking, PseudoPCA, PseudoFeatSelection, PseudoDESeq2,
    VolcanoGridByGroup,
)
from sctools.functionalanalysis import RunULM, MeltActsPadjToLong
from sctools.plots import PlotSignificanceHeatmap

# 16. Aggregate counts per (celltype, sample); PCA here is optional QC only,
#     never required for DEGs -- suitable_celltypes comes from your own
#     cell/replicate-count check (kept notebook-local, not in this package).
pdata = Pseudobulking(adata, celltype_col="celltype", sample_col="sample")
pdata = PseudoPCA(pdata, celltype_col="celltype", condition_col="condition")

# 17. Per-celltype DE: filter genes, run PyDESeq2 on raw pseudobulk counts, collect results
pdata_by_celltype = {ct: {} for ct in suitable_celltypes}
for ct in suitable_celltypes:
    pdata_by_celltype[ct]["pdata"] = PseudoFeatSelection(pdata, celltype=ct, celltype_col="celltype", plot=False)
    pdata_by_celltype[ct]["results_df"], pdata_by_celltype[ct]["data"] = PseudoDESeq2(
        pdata_by_celltype[ct]["pdata"], design_col="condition",
        normal_condition="CTRL", compare_condition="TREATED", plot_volcano=False,
    )

# 18. Volcano grid across celltypes
import pandas as pd
degs = pd.concat(
    [df["results_df"].assign(celltype=ct) for ct, df in pdata_by_celltype.items()]
).reset_index().rename(columns={"index": "gene_id"})
VolcanoGridByGroup(degs, group_col="celltype", col_gene="gene_id")

# 19. Hallmark activity (decoupler ULM) across celltypes -- RunULM handles ONE
#     celltype at a time (like PseudoFeatSelection/PseudoDESeq2), so you loop
#     yourself and choose the storage keys (namespaced by network here, so a
#     later run with a different net, e.g. progeny, won't overwrite this one).
import decoupler as dc
hallmark = dc.op.hallmark(organism="mouse")
for ct in suitable_celltypes:
    hm_acts, hm_padj = RunULM(pdata_by_celltype[ct]["data"], hallmark, contrast_name="TREATED.vs.CTRL", plot=False)
    pdata_by_celltype[ct]["hallmark_acts"] = hm_acts
    pdata_by_celltype[ct]["hallmark_padj"] = hm_padj

ulm_long = MeltActsPadjToLong(
    pdata_by_celltype, "hallmark_acts", "hallmark_padj", "TREATED.vs.CTRL", feature_col="hallmark",
)
heatmap_df, padj_df, annot_df = PlotSignificanceHeatmap(
    ulm_long, x="celltype", y="hallmark", value_col="score", pvalue_col="padj",
    restrict_to_significant=True, title="Hallmark activities (TREATED vs CTRL)",
)
```

## Typical co-expression network workflow (hdWGCNA)

Full tutorial with explanations: `tutoriais/07.hdWCGNA_tutorial.ipynb` (example data: bone marrow neutrophils of germ-free and SPF mice, Sheng et al. 2025).

```python
from sctools.hdwgcna import *

stages = ["G0", "G1", "G2", "G3", "G4", "G5a", "G5c"]

# 20. Inputs: SoupX counts in layers['counts'], remove a stage with too few cells
cells_per_group, sample_conditions = SummarizeWgcnaInput(adata, "celltype", "sample", "condition")
adata = PrepareWgcnaInput(
    adata, counts_layer="QC_filtered", required_cols=["sample", "condition", "celltype"],
    reduction="X_pca", group_col="celltype", exclude_groups=["G5b"],
)

# 21. Genes, metacells (per stage x sample) and the network matrix
adata = SelectWgcnaGenes(adata, fraction=0.05)
adata = BuildWgcnaMetacells(adata, group_by=["celltype", "sample"], ident_group="celltype", min_cells=90)
adata = SetWgcnaExpression(adata, groups=stages, group_by="celltype")

# 22. Correlation method and soft power
print(CheckBicorMad(adata))               # many MAD = 0 genes -> pearson
adata, power_table = TestWgcnaSoftPowers(adata, cor_method="pearson")
power = SelectWgcnaSoftPower(adata, r2_cutoff=0.80)
PlotWgcnaSoftPowers(adata, selected_power=power)

# 23. Network and modules
adata, module_sizes = BuildWgcnaNetwork(adata, power=power, network_type="signed")   # min_module_size=50 (default)
print(FlagSmallWgcnaModules(module_sizes, min_size=50))
PlotWgcnaDendrogram(adata)

# 24. Eigengenes (no Harmony: each sample is only WT or only KO) and kME
adata, mes = ComputeWgcnaEigengenes(adata, layer="QC_filtered_log1p", harmonize=False)
adata, modules_df = ComputeWgcnaKme(adata, group_by="celltype", groups=stages, layer="QC_filtered_log1p")
hub_genes = GetWgcnaHubGenes(adata, n_hubs=10)

# 25. GO enrichment with the network genes as background
databases = ["GO_Biological_Process_2023", "GO_Molecular_Function_2023"]
enrichment_df = RunWgcnaEnrichr(adata, databases=databases, organism="mouse", background="network")
enrichment_sig = SelectSignificantEnrichment(enrichment_df, padj_cutoff=0.05)
fig, ax = PlotWgcnaEnrichmentDotplot(enrichment_df, database=databases[0])
```

## Requirements

- Python ≥ 3.10
- anndata
- scanpy
- numpy
- pandas
- scipy
- matplotlib

## Author

Tahila Andrighetti — tahilaandrighetti@gmail.com | tahila@unicamp.br

---

> Code improvement and organization supported by [Claude Code](https://claude.ai/code) (Anthropic).
