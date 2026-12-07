"""
sctools.trajectory.monocle3
===========================

Monocle 3 trajectory and condition-dependent gene dynamics along pseudotime.

R is used only for Monocle 3 itself: the cell_data_set, partitions, principal
graph, pseudotime and model fits. Root node choice, p-values, multiple testing,
summaries and gene plots run in Python.

Requirements:
    Python: rpy2, scipy, statsmodels (LOWESS in PlotMonocleGene).
    R: monocle3, Matrix, SingleCellExperiment, SummarizedExperiment.

Workflow:
    BuildMonocleCds()             -> cell_data_set with raw counts and the existing UMAP
    ClusterMonocleCells()         -> Monocle clusters and partitions
    OrderMonocleCells()           -> principal graph per partition and pseudotime; root =
                                     node most occupied by the starting group (Monocle tutorial)
    PlotMonocleTrajectory()       -> plot_cells with the graph and the roots
    SummarizePseudotimeCoverage() -> pseudotime range per partition, condition and sample
    RunMonocleConditionTest()     -> quasipoisson fits + joint Wald F test, one partition
    AdjustMonocleTests()          -> global BH over all tested gene x partition pairs
    PlotMonoclePredictions()      -> fitted KO and WT curves of one gene (same model as the test)
    PlotMonocleGene()             -> LOWESS curve per animal, one panel per partition
    SaveMonoclePseudotime() / LoadMonoclePseudotime()
                                  -> partition and pseudotime in adata.obs, for Python plots

Statistical notes:
    - The model is ~ condition * splines::ns(pseudotime, df) with quasipoisson
      family and a true log(size factor) offset (Monocle source code).
    - Quasipoisson has no likelihood, so compare_models() returns NA. The test is
      a joint Wald F test on the condition terms, with the dispersion-scaled
      covariance and the residual df. F_stat is a test statistic, not an effect size.
    - fit_models() reads pseudotime and partitions from the cds itself, so the
      tests and predictions always need the cds from OrderMonocleCells.
    - Cells are modeled as independent observations; within-animal correlation
      is not accounted for, so p-values are anti-conservative with few animals.
      Per-animal curves are descriptive checks and do not establish
      replicate-aware statistical significance.
    - Pseudotime is not comparable between partitions (one root per partition).
"""

import logging

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.stats import false_discovery_control

logger = logging.getLogger(__name__)

__all__ = [
    "BuildMonocleCds",
    "ClusterMonocleCells",
    "OrderMonocleCells",
    "PlotMonocleTrajectory",
    "SummarizePseudotimeCoverage",
    "RunMonocleConditionTest",
    "AdjustMonocleTests",
    "PlotMonoclePredictions",
    "PlotMonocleGene",
    "SaveMonoclePseudotime",
    "LoadMonoclePseudotime",
]

PARTITION_KEY = "monocle3_partition"
PSEUDOTIME_KEY = "monocle3_pseudotime"

# R function shared by the test and the predictions: cells of one partition,
# with finite pseudotime and one of the two conditions. The first condition
# becomes the reference level, so coefficients mean tested minus reference.
_SUBSET_PARTITION_R = """
function(cds, partition, condition_col, levels) {
    pt <- monocle3::pseudotime(cds)
    cond <- as.character(SummarizedExperiment::colData(cds)[[condition_col]])
    keep <- monocle3::partitions(cds) == partition & is.finite(pt) & cond %in% levels
    cds <- cds[, keep]
    SummarizedExperiment::colData(cds)[[condition_col]] <- factor(cond[keep], levels = levels)
    cds
}
"""


def _ModelFormula(condition_col, spline_df):
    """Formula shared by the test and the predictions."""
    return f"~ {condition_col} * splines::ns(pseudotime, df = {spline_df})"


def _Monocle():
    """Load monocle3 in the R session and return rpy2.robjects."""
    from rpy2 import robjects as ro

    ro.r("suppressPackageStartupMessages(library(monocle3))")
    return ro


def _RNamedToSeries(r_vector, index):
    """Named R vector -> pandas Series aligned to index (cell order of adata)."""
    return pd.Series(np.asarray(r_vector), index=list(r_vector.names)).reindex(index)


# ----------------------------------------------------------------------
# Trajectory
# ----------------------------------------------------------------------


def BuildMonocleCds(
    adata,
    counts_layer="QC_filtered",
    obs_cols=("sample", "condition", "celltype"),
    umap_key="X_umap",
):
    """
    Create a Monocle 3 cell_data_set from AnnData, reusing the existing UMAP.

    adata : AnnData --> Cells x genes dataset.
    counts_layer : str --> Layer with raw (integer) counts. Monocle models counts.
    obs_cols : tuple[str] --> Cell metadata columns copied to the cds.
    umap_key : str --> Embedding stored as the Monocle "UMAP" reduction.

    Returns
    -------
    RS4 --> cell_data_set (genes x cells), with size factors and the UMAP.
    """
    from rpy2.robjects import numpy2ri, pandas2ri
    from rpy2.robjects.conversion import localconverter

    ro = _Monocle()

    # Genes x cells in CSC format = dgCMatrix layout, transferred without densifying.
    counts = sparse.csc_matrix(adata.layers[counts_layer].T)
    cells = ro.StrVector(adata.obs_names.astype(str))
    genes = ro.StrVector(adata.var_names.astype(str))
    meta = adata.obs[list(obs_cols)].astype(str)
    meta.index = adata.obs_names.astype(str)

    build = ro.r("""
    function(i, p, x, dims, genes, cells, meta, umap) {
        # numpy2ri gives 1-D arrays; Matrix needs plain vectors.
        counts <- Matrix::sparseMatrix(
            i = as.vector(i), p = as.vector(p), x = as.vector(x), dims = as.vector(dims),
            dimnames = list(genes, cells), index1 = FALSE
        )
        cds <- monocle3::new_cell_data_set(
            counts,
            cell_metadata = meta,
            gene_metadata = data.frame(gene_short_name = genes, row.names = genes)
        )
        rownames(umap) <- cells
        SingleCellExperiment::reducedDim(cds, "UMAP") <- umap
        cds
    }
    """)

    with localconverter(ro.default_converter + numpy2ri.converter + pandas2ri.converter):
        return build(
            counts.indices.astype(np.int32),
            counts.indptr.astype(np.int32),
            counts.data.astype(np.float64),
            np.asarray(counts.shape, dtype=np.int32),
            genes,
            cells,
            meta,
            np.asarray(adata.obsm[umap_key][:, :2], dtype=np.float64),
        )


def ClusterMonocleCells(
    adata,
    cds,
    k=20,
    partition_qval=0.05,
    seed=42,
    key_added=PARTITION_KEY,
):
    """
    Leiden clustering and partitions on the UMAP (monocle3::cluster_cells).

    adata : AnnData --> Same cells as cds; receives the partition labels.
    cds : RS4 --> cell_data_set from BuildMonocleCds.
    k : int --> Neighbors of the kNN graph (Monocle default 20).
    partition_qval : float --> Connectivity threshold between clusters (default 0.05).
    seed : int --> Random seed.
    key_added : str --> obs column for the partition labels (str).

    Returns
    -------
    RS4 --> cds with clusters and partitions.
    """
    ro = _Monocle()

    cds = ro.r("""
    function(cds, k, q, seed) {
        monocle3::cluster_cells(
            cds, reduction_method = "UMAP", cluster_method = "leiden",
            k = k, partition_qval = q, random_seed = seed
        )
    }
    """)(cds, int(k), float(partition_qval), int(seed))

    partitions = ro.r("""
    function(cds) {
        p <- monocle3::partitions(cds, reduction_method = "UMAP")
        setNames(as.character(p), names(p))
    }
    """)(cds)
    adata.obs[key_added] = pd.Categorical(_RNamedToSeries(partitions, adata.obs_names))

    return cds


def OrderMonocleCells(
    adata,
    cds,
    root_groups,
    group_col="celltype",
    use_partition=True,
    close_loop=False,
    seed=42,
    key_added=PSEUDOTIME_KEY,
    learn_graph_control=None,
):
    """
    Learn principal graphs and compute pseudotime with one root per partition.

    Following the Monocle tutorial, select the principal node nearest to the
    largest number of starting-group cells within each partition.

    With use_partition=False, all cells are merged into partition "1" (in the
    cds and in adata.obs) and one graph is learned over all cells. Downstream
    functions then use partition "1". Monocle partitions are groups that are
    not connected in the kNN graph, so the merged graph can link disconnected
    groups: check the trajectory plot.

    adata : AnnData --> Same cells as cds; receives the pseudotime.
    cds : RS4 --> Clustered Monocle cell_data_set.
    root_groups : dict | str --> use_partition=True: {partition: starting group},
                                 one entry per partition.
                                 use_partition=False: starting group (str).
    group_col : str --> Cell metadata column containing the groups.
    use_partition : bool --> False learns one graph over all cells (partition "1").
    close_loop : bool --> Whether to allow loop closure during graph learning.
    seed : int --> Random seed for graph learning.
    key_added : str --> Output pseudotime column in adata.obs.
    learn_graph_control : dict | None --> Monocle graph-learning options;
                                         None preserves its defaults.

    Returns
    -------
    RS4 --> cds with principal graphs, roots and pseudotime.
    """
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    ro = _Monocle()

    if use_partition:
        if not isinstance(root_groups, dict):
            raise TypeError("With use_partition=True, root_groups must be a dict {partition: group}.")
    else:
        if not isinstance(root_groups, str):
            raise TypeError("With use_partition=False, root_groups must be one group (str).")
        root_groups = {"1": root_groups}

        # One partition for all cells, so the tests and plots use partition "1".
        cds = ro.r("""
        function(cds) {
            cds@clusters[["UMAP"]]$partitions <- factor(
                setNames(rep("1", ncol(cds)), colnames(cds))
            )
            cds
        }
        """)(cds)
        adata.obs[PARTITION_KEY] = pd.Categorical(["1"] * adata.n_obs)

    root_groups = {str(part): str(group) for part, group in root_groups.items()}
    r_control = (
        ro.NULL
        if learn_graph_control is None
        else ro.ListVector(learn_graph_control)
    )

    # Learn the graph before selecting roots.
    cds = ro.r("""
    function(cds, use_partition, close_loop, seed, control) {
        set.seed(seed)
        monocle3::learn_graph(
            cds,
            use_partition = use_partition,
            close_loop = close_loop,
            learn_graph_control = control
        )
    }
    """)(cds, bool(use_partition), bool(close_loop), int(seed), r_control)

    # Align partitions, groups and nearest-node indices by cell barcode.
    graph_info = ro.r("""
    function(cds, group_col) {
        closest <- cds@principal_graph_aux[["UMAP"]]$pr_graph_cell_proj_closest_vertex
        partitions <- monocle3::partitions(cds, reduction_method = "UMAP")

        list(
            cells = data.frame(
                partition = as.character(partitions[colnames(cds)]),
                group = as.character(
                    SummarizedExperiment::colData(cds)[[group_col]]
                ),
                vertex = as.integer(closest[colnames(cds), 1])
            ),
            node_names = igraph::V(
                monocle3::principal_graph(cds)[["UMAP"]]
            )$name
        )
    }
    """)(cds, group_col)

    r_cells = graph_info.rx2("cells")
    with localconverter(ro.default_converter + pandas2ri.converter):
        cells = ro.conversion.rpy2py(r_cells)
    node_names = list(graph_info.rx2("node_names"))

    # Choose the node associated with most starting-group cells.
    root_nodes = []
    for part, part_cells in cells.groupby("partition"):
        if part not in root_groups:
            raise ValueError(f"No starting group specified for partition {part!r}.")

        group = root_groups[part]
        vertices = part_cells.loc[part_cells["group"] == group, "vertex"]

        if vertices.empty:
            raise ValueError(
                f"Partition {part!r} has no cells of group {group!r} "
                f"in {group_col!r}."
            )

        counts = vertices.value_counts()
        # Resolve ties by the smallest vertex index.
        vertex = counts[counts == counts.max()].index.min()
        root_node = node_names[int(vertex) - 1]  # R indices start at 1.
        root_nodes.append(root_node)

        logger.info(
            "Partition %s: root node %s (%d of %d %s cells)",
            part, root_node, counts.max(), len(vertices), group,
        )

    # Order cells from the selected principal nodes.
    cds = ro.r("""
    function(cds, nodes) {
        monocle3::order_cells(cds, root_pr_nodes = nodes)
    }
    """)(cds, ro.StrVector(root_nodes))

    # Transfer pseudotime, aligning to AnnData cell order.
    pseudotime = ro.r("function(cds) monocle3::pseudotime(cds)")(cds)
    adata.obs[key_added] = _RNamedToSeries(
        pseudotime, adata.obs_names
    ).astype(float)

    return cds


def PlotMonocleTrajectory(cds, color_by="celltype", width=1000, height=700, res=120):
    """
    Plot cells, principal graph and roots with monocle3::plot_cells.

    cds : RS4 --> cds from OrderMonocleCells.
    color_by : str --> Cell metadata column, or "pseudotime".
    width, height, res : int --> PNG size and resolution.

    Returns
    -------
    IPython.display.Image --> Shown when it is the last value of a cell.
    """
    from IPython.display import Image
    from rpy2.robjects.lib import grdevices

    ro = _Monocle()

    with grdevices.render_to_bytesio(grdevices.png, width=width, height=height, res=res) as img:
        ro.r("""
        function(cds, color_by) {
            print(monocle3::plot_cells(
                cds, color_cells_by = color_by, show_trajectory_graph = TRUE,
                label_cell_groups = FALSE, label_leaves = FALSE,
                label_branch_points = FALSE, label_roots = TRUE
            ))
        }
        """)(cds, color_by)

    return Image(data=img.getvalue())


def SummarizePseudotimeCoverage(
    adata,
    condition_col="condition",
    sample_col="sample",
    partition_key=PARTITION_KEY,
    pseudotime_key=PSEUDOTIME_KEY,
):
    """
    Pseudotime range per partition, condition and sample.

    The condition test compares curves, so all conditions should cover the same
    pseudotime range. Where one condition has no cells, its curve is extrapolated.

    Returns
    -------
    DataFrame --> n_cells, pt_min, pt_median, pt_max per group.
    """
    return (
        adata.obs
        .groupby([partition_key, condition_col, sample_col], observed=True)[pseudotime_key]
        .agg(n_cells="size", pt_min="min", pt_median="median", pt_max="max")
        .reset_index()
    )


# ----------------------------------------------------------------------
# Condition test along pseudotime
# ----------------------------------------------------------------------


def RunMonocleConditionTest(
    cds,
    partition,
    condition_col="condition",
    conditions=("WT", "KO"),
    terms="interaction",
    spline_df=3,
    min_cells=20,
    cores=1,
):
    """
    Test, gene by gene, if expression along pseudotime differs between conditions.

    Model (monocle3::fit_models, quasipoisson, log(size factor) offset):
        ~ condition * splines::ns(pseudotime, df = spline_df)
    Test: joint Wald F on the coefficients of the second condition,
        F = b' V^-1 b / df1, reference F(df1, residual df).
    F_stat is a test statistic, not an effect size, and has no direction:
    use PlotMonoclePredictions to see how the curves differ.

    Cells, partition and pseudotime come from the cds itself, because
    fit_models() reads pseudotime from the cds and not from colData.

    cds : RS4 --> cds from OrderMonocleCells.
    partition : str --> Partition to test. Partitions are fitted separately.
    condition_col : str --> cds column with the conditions.
    conditions : tuple[str] --> (reference, tested). Other values are excluded.
    terms : str --> "interaction": curve shape differs (df1 = spline_df).
                    "condition": any difference, shape or constant shift (df1 = spline_df + 1).
    spline_df : int --> Spline degrees of freedom (3: Monocle plotting default).
    min_cells : int --> Keep genes with counts > 0 in at least this many cells of
                        the partition, pooling conditions (does not bias the test).
    cores : int --> fit_models cores. 4 cores used ~18 GB in a 7,000-cell partition.

    Returns
    -------
    DataFrame --> gene_id, partition, status, F_stat, df1, df2, p_value.
                  Use AdjustMonocleTests on all partitions for q-values.
    """
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    if terms not in ("interaction", "condition"):
        raise ValueError(f"terms must be 'interaction' or 'condition', not {terms!r}.")

    ro = _Monocle()

    tested = conditions[1]
    # Coefficient names: "conditionKO" (shift) and "conditionKO:splines::ns(...)k" (shape).
    pattern = f"^{condition_col}{tested}" + (":" if terms == "interaction" else "")
    expected_df1 = spline_df if terms == "interaction" else spline_df + 1

    cds_part = ro.r(_SUBSET_PARTITION_R)(
        cds, str(partition), condition_col, ro.StrVector(list(conditions))
    )

    fit_and_wald = ro.r("""
    function(cds, formula, pattern, min_cells, cores) {
        detected <- Matrix::rowSums(SingleCellExperiment::counts(cds) > 0)
        cds <- cds[detected >= min_cells, ]
        message("Cells: ", ncol(cds), " | Genes: ", nrow(cds))

        fits <- monocle3::fit_models(
            cds, model_formula_str = formula,
            expression_family = "quasipoisson", cores = cores, verbose = FALSE
        )

        # Only the Wald statistic leaves R; the fitted models are discarded.
        wald <- vapply(seq_len(nrow(fits)), function(i) {
            if (fits$status[[i]] != "OK") return(rep(NA_real_, 3))
            b <- stats::coef(fits$model[[i]])
            idx <- grep(pattern, names(b))
            V <- fits$model_summary[[i]]$cov.scaled[idx, idx, drop = FALSE]
            f <- tryCatch(
                drop(crossprod(b[idx], solve(V, b[idx]))) / length(idx),
                error = function(e) NA_real_
            )
            c(f, length(idx), fits$model[[i]]$df)
        }, numeric(3))

        data.frame(
            gene_id = fits$gene_id, status = fits$status,
            F_stat = wald[1, ], df1 = wald[2, ], df2 = wald[3, ]
        )
    }
    """)

    r_result = fit_and_wald(
        cds_part, _ModelFormula(condition_col, spline_df), pattern, int(min_cells), int(cores)
    )
    with localconverter(ro.default_converter + pandas2ri.converter):
        result = ro.conversion.rpy2py(r_result).reset_index(drop=True)
    ro.r("invisible(gc())")

    # Aliased or missing coefficients give the wrong number of terms: not testable.
    result.loc[result["df1"] != expected_df1, "F_stat"] = np.nan
    result["p_value"] = stats.f.sf(result["F_stat"], result["df1"], result["df2"])
    result.insert(1, "partition", str(partition))

    logger.info(
        "Partition %s: %d genes tested, %d failed",
        partition, result["p_value"].notna().sum(), result["p_value"].isna().sum(),
    )
    return result


def AdjustMonocleTests(results):
    """
    Combine per-partition tests and adjust with one global BH.

    The family is every gene x partition pair with a finite p-value.

    results : list[DataFrame] | dict[str, DataFrame] --> RunMonocleConditionTest outputs.

    Returns
    -------
    DataFrame --> All rows, plus q_value_global, sorted by it.
                  Significance: q_value_global < 0.05.
    """
    combined = pd.concat(results, ignore_index=True)
    tested = np.isfinite(combined["p_value"])

    combined["q_value_global"] = np.nan
    combined.loc[tested, "q_value_global"] = false_discovery_control(
        combined.loc[tested, "p_value"], method="bh"
    )
    return combined.sort_values("q_value_global", na_position="last", ignore_index=True)


def PlotMonoclePredictions(
    cds,
    gene,
    partitions,
    condition_col="condition",
    conditions=("WT", "KO"),
    spline_df=3,
    palette=None,
    n_points=200,
    panel_size=(5, 4),
):
    """
    Fitted curves of one gene per condition, one panel per partition.

    Refits only this gene with the same model as RunMonocleConditionTest
    (same cells, formula, family and offset) and predicts it with
    monocle3::model_predictions on a pseudotime grid, at Size_Factor = 1.
    The y axis is the predicted mean count of a cell with size factor 1, on a
    log scale. The curves show what the test compares; they are not a test of
    replicate consistency (see PlotMonocleGene).

    cds : RS4 --> cds from OrderMonocleCells.
    gene : str --> Gene to plot (row name of the cds).
    partitions : list[str] --> One panel per partition, in this order (e.g. ["2", "1"]).
    condition_col : str --> cds column with the conditions.
    conditions : tuple[str] --> (reference, tested), as in the test.
    spline_df : int --> Spline degrees of freedom, as in the test.
    palette : dict | None --> Color per condition; None uses tab10 in this order.
    n_points : int --> Grid points along pseudotime.
    panel_size : tuple --> Width and height of each panel.

    Returns
    -------
    Figure --> Matplotlib figure.
    """
    import matplotlib.pyplot as plt
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    ro = _Monocle()
    # Same cell selection as RunMonocleConditionTest (partition, finite
    # pseudotime, the two conditions, reference level first).
    subset = ro.r(_SUBSET_PARTITION_R)
    # R function run once per partition: fit one gene, predict two curves.
    predict = ro.r("""
    function(cds, gene, partition, subset, formula, condition_col, levels, n_points) {
        # Keep only this gene first (small object), then the partition cells.
        cds <- subset(cds[gene, ], partition, condition_col, levels)

        # Same model as the test: formula, quasipoisson family, size factor offset.
        fit <- monocle3::fit_models(
            cds, model_formula_str = formula,
            expression_family = "quasipoisson", verbose = FALSE
        )

        # Prediction grid: n_points along the pseudotime range of the fitted
        # cells, repeated for each condition (one row per point x condition).
        pt <- monocle3::pseudotime(cds)
        grid <- expand.grid(
            pseudotime = seq(min(pt), max(pt), length.out = n_points),
            condition = levels, stringsAsFactors = FALSE
        )
        # Use the real condition column name and the same factor levels as the fit.
        names(grid)[2] <- condition_col
        grid[[condition_col]] <- factor(grid[[condition_col]], levels = levels)
        # Size_Factor = 1 is the offset: predictions are on a common depth scale.
        grid$Size_Factor <- 1

        # Predicted mean count per grid row (type = "response"). The fit keeps
        # the spline knots of the fitted cells, so the grid uses the same basis.
        grid$prediction <- as.numeric(monocle3::model_predictions(fit, grid))
        # "OK" or "FAIL"; a failed fit gives NA predictions.
        grid$status <- fit$status[[1]]
        grid
    }
    """)

    if palette is None:
        palette = dict(zip(conditions, plt.cm.tab10.colors))
    formula = _ModelFormula(condition_col, spline_df)

    fig, axes = plt.subplots(
        1, len(partitions), sharey=True, squeeze=False,
        figsize=(panel_size[0] * len(partitions), panel_size[1]),
    )
    for ax, part in zip(axes[0], partitions):
        # Fit and predict in R; only the small grid table comes back to Python.
        r_curves = predict(
            cds, gene, str(part), subset, formula,
            condition_col, ro.StrVector(list(conditions)), int(n_points),
        )
        with localconverter(ro.default_converter + pandas2ri.converter):
            curves = ro.conversion.rpy2py(r_curves)
        if curves["status"].iloc[0] != "OK":
            logger.warning("%s, partition %s: model fit failed, no curve.", gene, part)

        # One line per condition along pseudotime.
        for condition in conditions:
            curve = curves[curves[condition_col].astype(str) == condition]
            ax.plot(curve["pseudotime"], curve["prediction"], color=palette[condition],
                    linewidth=2, label=condition)
        # Log y axis, as the model is on the log scale. Values near 0 look far
        # apart on this axis.
        ax.set(title=f"Partition {part}", xlabel="Pseudotime", yscale="log")

    axes[0, 0].set_ylabel("Predicted counts (size factor 1)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(gene)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Reuse and plots
# ----------------------------------------------------------------------


def SaveMonoclePseudotime(
    adata,
    filename,
    partition_key=PARTITION_KEY,
    pseudotime_key=PSEUDOTIME_KEY,
):
    """
    Save partition and pseudotime per cell to a .tsv file.

    This is for Python plots in a new session (PlotMonocleGene). It does not
    save the cds: the test and the predictions need the cds from OrderMonocleCells.

    adata : AnnData --> With partition and pseudotime in obs.
    filename : str | Path --> Output .tsv.
    """
    adata.obs[[partition_key, pseudotime_key]].to_csv(filename, sep="\t", index_label="cell")


def LoadMonoclePseudotime(
    adata,
    filename,
    partition_key=PARTITION_KEY,
    pseudotime_key=PSEUDOTIME_KEY,
):
    """
    Load partition and pseudotime saved by SaveMonoclePseudotime into adata.obs.

    Only adata.obs is restored, not the cds (graph, roots, pseudotime in R).

    adata : AnnData --> Must contain the same cells as the saved file.
    filename : str | Path --> .tsv from SaveMonoclePseudotime.
    """
    saved = pd.read_csv(filename, sep="\t", index_col="cell", dtype={partition_key: str})

    missing = adata.obs_names.difference(saved.index)
    if len(missing):
        raise ValueError(f"{len(missing)} cells of adata are not in {filename}, e.g. {list(missing[:3])}.")

    saved = saved.reindex(adata.obs_names)
    adata.obs[partition_key] = pd.Categorical(saved[partition_key])
    adata.obs[pseudotime_key] = saved[pseudotime_key].astype(float)


def _PlotSampleCurves(ax, data, palette, frac):
    """LOWESS curve per sample: color by condition, line style by sample."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    styles = ["-", "--", ":", "-."]
    for condition, color in palette.items():
        samples = sorted(data.loc[data["condition"] == condition, "sample"].unique())
        for i, sample in enumerate(samples):
            subset = data[data["sample"] == sample]
            curve = lowess(subset["expression"], subset["pseudotime"], frac=frac, it=0)
            ax.plot(
                curve[:, 0], curve[:, 1], color=color,
                linestyle=styles[i % len(styles)], linewidth=2, label=sample,
            )


def PlotMonocleGene(
    adata,
    gene,
    partitions,
    layer="QC_filtered_log1p",
    condition_col="condition",
    sample_col="sample",
    palette=None,
    frac=0.3,
    panel_size=(5, 4),
    partition_key=PARTITION_KEY,
    pseudotime_key=PSEUDOTIME_KEY,
):
    """
    Expression of one gene along pseudotime, one LOWESS curve per animal.

    Descriptive check only: the curves smooth log-normalized expression, not the
    fitted model (see PlotMonoclePredictions). They show if animals of the same
    condition agree, but they do not establish replicate-aware significance.
    The y axis is shared; the x axis is not, because pseudotime is not
    comparable between partitions.

    adata : AnnData --> With partition and pseudotime in obs.
    gene : str --> Gene to plot.
    partitions : list[str] --> One panel per partition, in this order (e.g. ["2", "1"]).
    layer : str --> Log-normalized expression layer.
    condition_col, sample_col : str --> obs columns.
    palette : dict | None --> Color per condition; None uses tab10 in sorted order.
    frac : float --> LOWESS fraction of cells per local fit.
    panel_size : tuple --> Width and height of each panel.

    Returns
    -------
    Figure --> Matplotlib figure.
    """
    import matplotlib.pyplot as plt

    expression = adata[:, gene].layers[layer]
    expression = expression.toarray().ravel() if sparse.issparse(expression) else np.ravel(expression)

    data = pd.DataFrame({
        "partition": adata.obs[partition_key].astype(str).to_numpy(),
        "pseudotime": adata.obs[pseudotime_key].to_numpy(dtype=float),
        "condition": adata.obs[condition_col].astype(str).to_numpy(),
        "sample": adata.obs[sample_col].astype(str).to_numpy(),
        "expression": expression,
    })
    data = data[np.isfinite(data["pseudotime"])]

    if palette is None:
        palette = dict(zip(sorted(data["condition"].unique()), plt.cm.tab10.colors))

    fig, axes = plt.subplots(
        1, len(partitions), sharey=True, squeeze=False,
        figsize=(panel_size[0] * len(partitions), panel_size[1]),
    )
    for ax, part in zip(axes[0], partitions):
        _PlotSampleCurves(ax, data[data["partition"] == str(part)], palette, frac)
        ax.set(title=f"Partition {part}", xlabel="Pseudotime")

    axes[0, 0].set_ylabel(f"Expression ({layer})")
    axes[0, 0].legend(frameon=False, title="Sample")
    fig.suptitle(gene)
    fig.tight_layout()
    return fig
