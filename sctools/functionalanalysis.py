"""
sctools.functionalanalysis
===========================

Feature-set / pathway activity analysis (decoupler ULM) on top of pseudobulk
differential expression results from `sctools.degs`.

Generic over the network (dc.op.hallmark, dc.op.progeny, dc.op.collectri, or
any other decoupler net) and its feature naming -- nothing here is specific
to MSigDB hallmarks.

hallmark = dc.op.hallmark(organism="mouse")
progeny = dc.op.progeny(organism="mouse")
collectri = dc.op.collectri(organism="mouse")


Typical usage order:
    PrepareULMInput()              -> optional: build one celltype's ULM input from a long-format DE table (e.g. reloaded from CSV in a separate notebook); skip this if you still have `PseudoDESeq2`'s `data` in memory
    RunULM()                       -> run ULM for ONE input against any net, + optional barplot (pass `ax=` for a grid)
    RunGSEAByCelltype()            -> GSEA (ranked by DE stat) for every celltype of a long-format DE table, returns a long table for PlotSignificanceHeatmap
    MeltActsPadjToLong()           -> combine several celltypes' stored acts/padj into one tidy table
    BuildSignificantFeatureTable() -> long-format table restricted to significant hits, + category/direction columns
    SummarizeFeatureCategories()   -> per-celltype/category summary from that table

Over-representation analysis (ORA) of a gene list (e.g. up or down DEGs),
offline, on any net (e.g. `LoadMSigDBCollection("go.bp")`):
    RunOra()                       -> one-sided hypergeometric test + BH, for ONE gene list against a required background (the tested genes)
    OraGeneTermTables()            -> gene-to-term table and gene x term 0/1 matrix of the significant terms
    PlotOraBarplot()               -> bars = n genes, color = -log10(padj), gene names inside the bars

The heatmap itself is `sctools.plots.PlotSignificanceHeatmap` -- generic
(any long-format table with an x column, a y column, a color value column,
and a p-value/padj column), not defined here since it isn't specific to
functional analysis either. Pass `restrict_to_significant=True` to only
show y-values (e.g. hallmarks) that are significant in at least one x (e.g.
celltype); its own `category_map` param takes the same `{category:
[features]}` shape as `_BuildFeatureToCategoryMap`/`BuildSignificantFeatureTable`.

`RunULM` runs on a single input, matching `sctools.degs.PseudoFeatSelection`/
`PseudoDESeq2`'s "one call per celltype, loop lives in the caller" pattern
instead of looping internally over a `pdata_by_celltype` dict. Its `data`
argument is typically `PseudoDESeq2`'s second return value -- that function
is the boundary between DEGs (`sctools.degs`) and functional analysis
(this module), when both run in the same session/notebook.

When DEGs and functional analysis run in *separate* notebooks instead (DE
results reloaded from a long-format CSV rather than kept in memory),
`PseudoDESeq2`'s `data` no longer exists as an object -- use
`PrepareULMInput` to rebuild the same 1-row-per-contrast shape from that
long table, one celltype at a time.

`_BuildFeatureToCategoryMap`'s `prefix` param strips a naming-convention
prefix (e.g. `prefix="HALLMARK_"` for MSigDB) -- leave it empty for feature
sets with no such prefix (progeny pathways, collectri TFs, ...).
`BuildSignificantFeatureTable`/`SummarizeFeatureCategories` derive their
"direction" labels (e.g. "increased_in_ANTIB") from the actual
`compare_condition` half of `contrast_name` (`"{compare_condition}.vs.
{normal_condition}"`) rather than a hardcoded "KO"/"WT" -- works for any
two-condition contrast name.

Gene profile correlation (pseudobulk expression of one target gene vs every
other gene, across an ordered set of stages, e.g. maturation/pseudotime --
not tied to functional gene sets/networks like the ULM section above, but
kept here since it's the other kind of "which genes matter" analysis run on
top of the same pseudobulk `pdata`):

Typical usage order:
    SummarizePseudobulkExpression()    -> log2(CPM+1) + per-sample/gene profile z-score for one or more genes across an ordered stage axis
    PlotPseudobulkExpression()         -> mean +/- SD profile plot (or z-score) per condition, with individual sample points
    CalculateGeneProfileCorrelations() -> correlate one target gene's stage profile against every other gene, per sample, combined per condition (Fisher z), with an analytic and a permutation p-value
    SelectTopCorrelatedGenes()         -> filter/rank that table's strongest hits for one condition

`CalculateGeneProfileCorrelations` computes its own per-condition BH-adjusted
`padj` (via the private `_AdjustPValuesBH`) -- independent from any DESeq2/
ULM significance elsewhere in the package, since this is a different
statistical test (profile correlation, not differential expression/pathway
activity).

`CalculateGeneCellCorrelations` answers the same "which genes track my
target gene" question directly from single-cell `adata` instead of
pseudobulk `pdata`, correlating using individual cells (mixing all
maturation stages together within a sample) rather than one point per
stage. It is a complement/robustness check for `CalculateGeneProfileCorrelations`,
not a replacement -- run both and compare `correlation_table`s if you want
to see whether a stage-profile trend also holds cell-to-cell. Shares the
same Fisher-z combination and output schema (via the same private helpers),
so `SelectTopCorrelatedGenes` works on its `correlation_table` unchanged.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import sparse
from scipy.stats import norm

logger = logging.getLogger(__name__)

__all__ = [
    "PrepareULMInput",
    "RunULM",
    "ULMPlot",
    "RunGSEAByCelltype",
    "MeltActsPadjToLong",
    "BuildSignificantFeatureTable",
    "SummarizeFeatureCategories",
    "SummarizePseudobulkExpression",
    "PlotPseudobulkExpression",
    "CalculateGeneProfileCorrelations",
    "CalculateGeneCellCorrelations",
    "SelectTopCorrelatedGenes",
    "LoadHallmarkCategories",
    "LoadMSigDBCollection",
    "GetGseaLeadingEdges",
    "PlotLeadingEdgeByCelltype",
    "RunOra",
    "OraGeneTermTables",
    "PlotOraBarplot",
]


def LoadHallmarkCategories(
    path: str | Path = "/home/tahila/0.resources/hallmark_categories.json",
) -> dict[str, list[str]]:
    """
    Load the hallmark category map used to group ULM and GSEA heatmaps.

    Reads a JSON file of {category: [hallmark names]}, so the categories can be
    edited without touching the notebook. The order of the categories and of
    the hallmarks in each one is kept, and it sets the row order of the heatmaps.
    """
    with open(path) as f:
        return json.load(f)


# GMT file suffix of each organism in the MSigDB release
_MSIGDB_SUFFIX = {"mouse": "Mm", "human": "Hs"}

# MSigDB collections: {name: (content, {organism: GMT file stem})}.
# An organism is missing when MSigDB has no native collection for it.
_MSIGDB_COLLECTIONS = {
    "hallmark": ("hallmark", {"mouse": "mh.all", "human": "h.all"}),
    "go.bp": ("GO biological process", {"mouse": "m5.go.bp", "human": "c5.go.bp"}),
    "go.cc": ("GO cellular component", {"mouse": "m5.go.cc", "human": "c5.go.cc"}),
    "go.mf": ("GO molecular function", {"mouse": "m5.go.mf", "human": "c5.go.mf"}),
    "reactome": ("Reactome pathways", {"mouse": "m2.cp.reactome", "human": "c2.cp.reactome"}),
    "wikipathways": ("WikiPathways", {"mouse": "m2.cp.wikipathways", "human": "c2.cp.wikipathways"}),
    "biocarta": ("BioCarta pathways", {"mouse": "m2.cp.biocarta", "human": "c2.cp.biocarta"}),
    "kegg": ("KEGG pathways (legacy)", {"human": "c2.cp.kegg_legacy"}),
    "kegg.medicus": ("KEGG MEDICUS pathways", {"human": "c2.cp.kegg_medicus"}),
    "pid": ("PID pathways", {"human": "c2.cp.pid"}),
    "cgp": ("chemical and genetic perturbations", {"mouse": "m2.cgp", "human": "c2.cgp"}),
    "tf.gtrd": ("TF targets (GTRD)", {"mouse": "m3.gtrd", "human": "c3.tft.gtrd"}),
    "tf.legacy": ("TF targets (legacy)", {"human": "c3.tft.tft_legacy"}),
    "mir.mirdb": ("miRNA targets (miRDB)", {"mouse": "m3.mirdb", "human": "c3.mir.mirdb"}),
    "mir.legacy": ("miRNA targets (legacy)", {"human": "c3.mir.mir_legacy"}),
    "celltype": ("cell type signatures", {"mouse": "m8.all", "human": "c8.all"}),
    "positional": ("positional", {"mouse": "m1.all", "human": "c1.all"}),
    "mpt": ("mammalian phenotype ontology", {"mouse": "m5.mpt"}),
    "hpo": ("human phenotype ontology", {"human": "c5.hpo"}),
    "immunesigdb": ("ImmuneSigDB", {"human": "c7.immunesigdb"}),
    "vaccine": ("vaccine response", {"human": "c7.vax"}),
    "oncogenic": ("oncogenic signatures", {"human": "c6.all"}),
    "cancer.3ca": ("cancer cell atlas", {"human": "c4.3ca"}),
    "cancer.cgn": ("cancer gene neighborhoods", {"human": "c4.cgn"}),
    "cancer.cm": ("cancer modules", {"human": "c4.cm"}),
}


def LoadMSigDBCollection(
    collection: str = "go.bp",
    *,
    organism: str = "mouse",
    gmt_dir: str | Path = "/home/tahila/0.resources",
    msigdb_version: str = "2025.1",
    filter_sets: bool = False,
    genes=None,
    min_size: int = 15,
    max_size: int = 500,
) -> pd.DataFrame:
    """
    Load an organism-specific MSigDB GMT as a decoupler network.

    collection : str --> Collection defined in _MSIGDB_COLLECTIONS.
    organism : str --> "mouse" or "human".
    gmt_dir : str | Path --> Folder containing the GMT files.
    msigdb_version : str --> Fixed MSigDB release.
    filter_sets : bool --> Filter sets by size after intersecting with genes.
    genes : iterable | None --> Genes in the ranking; required when filtering. 
        - Provide if you have a speciqfic gene universe to intersect with the GMT sets. 
        - If None, no filtering is applied.
    min_size : int --> Minimum number of matched genes per set, inclusive.
    max_size : int --> Maximum number of matched genes per set, inclusive.

    Returns
    -------
    pd.DataFrame
        Unique source-target pairs. When filtering, contains only matched
        genes from sets within the requested size range.
    """
    if organism not in _MSIGDB_SUFFIX:
        raise ValueError(
            f"organism='{organism}' not valid. "
            f"Options: {list(_MSIGDB_SUFFIX)}."
        )

    available = {
        k: v
        for k, (v, stems) in _MSIGDB_COLLECTIONS.items()
        if organism in stems
    }
    if collection not in available:
        options = "\n".join(
            f"  {k:14s}{v}" for k, v in available.items()
        )
        raise ValueError(
            f"collection='{collection}' not available for "
            f"organism='{organism}'. Options:\n{options}"
        )

    if filter_sets:
        if genes is None:
            raise ValueError(
                "Provide the ranking genes in 'genes' when filter_sets=True."
            )
        if not 1 <= min_size <= max_size:
            raise ValueError("Expected 1 <= min_size <= max_size.")

        genes = set(genes)
        if not genes:
            raise ValueError("'genes' must not be empty.")

    suffix = _MSIGDB_SUFFIX[organism]
    stem = _MSIGDB_COLLECTIONS[collection][1][organism]
    gmt_name = f"{stem}.v{msigdb_version}.{suffix}.symbols.gmt"

    gmt_dir = Path(gmt_dir)
    gmt_dir.mkdir(parents=True, exist_ok=True)
    gmt_path = gmt_dir / gmt_name

    if not gmt_path.exists():
        import urllib.request

        url = (
            "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/"
            f"{msigdb_version}.{suffix}/{gmt_name}"
        )
        logger.info("Downloading %s", url)
        urllib.request.urlretrieve(url, gmt_path)

    # GMT line: set name, description, gene1, gene2, ...
    rows = []
    with open(gmt_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            name, _, *members = line.rstrip("\r\n").split("\t")
            rows.extend((name, gene) for gene in members if gene)

    net = pd.DataFrame(rows, columns=["source", "target"])
    net["source"] = net["source"].str.replace(
        r"^(HALLMARK|GOBP|GOCC|GOMF|REACTOME|WP|BIOCARTA|MP|HP|PID|KEGG_MEDICUS|KEGG)_",
        "",
        regex=True,
    )
    net = net.drop_duplicates(ignore_index=True)

    if filter_sets:
        n_before = net["source"].nunique()

        # Count only genes present in the ranking.
        net = net.loc[net["target"].isin(genes)].copy()
        sizes = net.groupby("source")["target"].nunique()
        keep = sizes.index[sizes.between(min_size, max_size)]
        net = net.loc[net["source"].isin(keep)].reset_index(drop=True)

        logger.info(
            "Size filter [%d, %d]: %d of %d gene sets retained",
            min_size,
            max_size,
            net["source"].nunique(),
            n_before,
        )

    logger.info(
        "%s: %d gene sets, %d genes",
        gmt_name,
        net["source"].nunique(),
        net["target"].nunique(),
    )
    return net



#####################################################################
#### ULM Enrichment


def PrepareULMInput(
    long_df: pd.DataFrame,
    celltype: str,
    *,
    celltype_col: str = "celltype",
    gene_col: str = "gene_id",
    value_col: str = "stat",
    contrast_name: str = "KO.vs.WT",
) -> pd.DataFrame:
    """
    Build one celltype's 1-row ULM input matrix from a long-format DE table.

    Rebuilds the same shape `PseudoDESeq2` builds in memory (`data`), for
    when DEGs and functional analysis run in separate notebooks and the DE
    results were reloaded from a long-format CSV (one row per
    (celltype, gene)) instead.

    `value_col` defaults to "stat" -- PyDESeq2's Wald statistic, the same
    column `sctools.degs.PseudoDESeq2` itself uses to build its `data`
    return value. Pass a different `value_col` if your long table's effect
    size comes from elsewhere (e.g. a different DE method/column).
    """
    sub = long_df[long_df[celltype_col] == celltype]

    if sub.empty:
        raise ValueError(
            f"celltype='{celltype}' not found in long_df['{celltype_col}']. "
            f"Available: {sorted(long_df[celltype_col].unique())}."
        )

    sub = sub.set_index(gene_col)

    return sub[[value_col]].T.rename(index={value_col: contrast_name})


def MeltActsPadjToLong(
    source,
    name_df_acts: str,
    name_df_padj: str,
    contrast_name: str,
    feature_col: str = "feature",
) -> pd.DataFrame:
    """
    Melt each celltype's 1-row (contrast) acts/padj tables into one long
    table: one row per (celltype, feature), with columns
    [celltype, feature_col, "contrast", "score", "padj"].

    `source` accepts either:
    - a `pdata_by_celltype` dict, i.e. `{celltype: {name_df_acts: hm_acts,
      name_df_padj: hm_padj}}`, built by your own per-celltype loop over
      `RunULM` (`pdata_by_celltype[celltype][name_df_acts/padj] = hm_acts/hm_padj`).
    - a single pseudobulk `pdata` AnnData with `pdata.uns[name_df_acts]`/
      `pdata.uns[name_df_padj]` already holding `{celltype: hm_acts}`/
      `{celltype: hm_padj}` dicts -- lets acts/padj live on the same object
      you already have in scope (e.g. when DEGs and functional analysis run
      in separate notebooks and only `pdata` was reloaded, not a
      `pdata_by_celltype` dict) instead of a separate loose dict.
    """
    if hasattr(source, "uns"):
        acts_by_celltype = source.uns.get(name_df_acts, {})
        padj_by_celltype = source.uns.get(name_df_padj, {})
        pdata_by_celltype = {
            celltype: {name_df_acts: acts_by_celltype.get(celltype), name_df_padj: padj_by_celltype.get(celltype)}
            for celltype in set(acts_by_celltype) | set(padj_by_celltype)
        }
    else:
        pdata_by_celltype = source

    records = []

    for celltype, d in pdata_by_celltype.items():
        hm_acts = d.get(name_df_acts)
        hm_padj = d.get(name_df_padj)

        if hm_acts is None or hm_padj is None:
            continue
        if contrast_name not in hm_acts.index or contrast_name not in hm_padj.index:
            continue

        scores = hm_acts.loc[contrast_name]
        padjs = hm_padj.loc[contrast_name]

        for feature in scores.index:
            records.append({
                "celltype": celltype,
                feature_col: feature,
                "contrast": contrast_name,
                "score": scores[feature],
                "padj": padjs.get(feature, np.nan),
            })

    return pd.DataFrame(records)


def RunULM(
    data,
    net,
    *,
    contrast_name: str = "KO.vs.WT",
    padj_threshold: float = 0.05,
    plot: bool = True,
    ax=None,
    save_path: str | None = None,
    figsize=(6, 5),
    dpi: int = 300,
    title: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run ULM for one input against any decoupler network, and optionally
    plot a barplot of the significant activities.

    `data` is whatever `dc.mt.ulm` accepts -- typically one celltype's
    `PseudoDESeq2` `data` (a 1-row stat table), but also a full pseudobulk
    AnnData if you want activities per sample instead of per contrast.

    This runs on ONE input; to cover several celltypes, loop over your own
    celltypes and call this once per celltype, storing `hm_acts`/`hm_padj`
    yourself -- either in a `pdata_by_celltype` dict (e.g.
    `pdata_by_celltype[ct]["hallmark_acts"] = hm_acts`) or directly on a
    single `pdata` AnnData (e.g. `pdata.uns["hallmark_acts"][ct] = hm_acts`).
    See `MeltActsPadjToLong`, which accepts either, to combine what you
    stored back into one tidy table for `sctools.plots.PlotSignificanceHeatmap`. Pass
    `ax` (e.g. one panel of your own `plt.subplots` grid) to draw several
    celltypes' barplots into a shared grid figure instead of one figure per
    celltype -- when `ax` is given, `RunULM` only draws into it and sets its
    title; it doesn't show/save/close the figure, since you own its
    lifecycle in that case (`save_path`/`plot`/`dpi` are ignored).

    Parameters
    ----------
    data : network input passed to `dc.mt.ulm` (e.g. a PseudoDESeq2 `data` row, or an AnnData).
    net : network passed to `dc.mt.ulm` -- any decoupler net (hallmark, progeny, collectri, ...).
    contrast_name : str --> Row in `hm_acts`/`hm_padj` used to select which
        activities to barplot (e.g. "KO.vs.WT"). If not found (e.g. `data`
        has one row per sample rather than per contrast), the barplot is
        skipped but `hm_acts`/`hm_padj` are still returned.
    padj_threshold : float --> Significance cutoff (for the barplot only).
    plot : bool --> Whether to display the barplot. Ignored if `ax` is given.
    ax : matplotlib Axes or None --> Draw into this existing Axes (e.g. one
        panel of a grid) instead of creating a new figure.
    save_path : str or None --> If provided, the barplot is saved here.
        Ignored if `ax` is given -- save the whole shared figure yourself once.
    dpi : int --> Resolution for the saved image. Ignored if `ax` is given.
    title : str or None --> Barplot title. Defaults to `contrast_name`.

    Returns
    -------
    hm_acts, hm_padj : pd.DataFrame
    """
    import decoupler as dc

    hm_acts, hm_padj = dc.mt.ulm(data=data, net=net)

    if contrast_name not in hm_padj.index:
        if ax is not None:
            ax.set_title(title or contrast_name)
            ax.axis("off")
        return hm_acts, hm_padj

    msk = (hm_padj.T < padj_threshold).iloc[:, 0]
    hm_sig = hm_acts.loc[:, msk]

    if hm_sig.shape[1] == 0:
        print(f"No significant activities for '{contrast_name}'.")
        if ax is not None:
            ax.set_title(title or contrast_name)
            ax.text(0.5, 0.5, "no significant\nactivities", ha="center", va="center", fontsize=8)
            ax.axis("off")
        return hm_acts, hm_padj

    if plot or save_path is not None or ax is not None:
        if ax is not None:
            dc.pl.barplot(data=hm_sig, name=contrast_name, ax=ax)
            ax.set_title(title or contrast_name)
        else:
            dc.pl.barplot(data=hm_sig, name=contrast_name, figsize=figsize, return_fig=True)
            plt.title(title or contrast_name)

            if save_path is not None:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=dpi, bbox_inches="tight")

            if plot:
                plt.show()

            plt.close()

    return hm_acts, hm_padj


def ULMPlot(
    pdata_by_celltype, dataset, contrast_name, save_plot_dir, enrich_name,
    plot_bar: bool = True, n_cols=4, barplot_panel_size=(4, 4), heatmap_figsize=(10, 8),
    category_map: dict | None = None
):
    """
    Run ULM for every celltype, plot a grid of barplots and one significance heatmap.

    For each celltype, `RunULM` is run on `pdata_by_celltype[celltype]["data"]`,
    and its activities and padj are stored back in the dict as
    `{enrich_name}_acts` and `{enrich_name}_padj`. The results are then melted
    with `MeltActsPadjToLong` and drawn with `PlotSignificanceHeatmap`
    (only features with padj < 0.05 in at least one celltype).

    Parameters
    ----------
    pdata_by_celltype : dict --> {celltype: {"data": ULM input, ...}}, e.g. from PseudoDESeq2.
    dataset : network passed to `dc.mt.ulm` (hallmark, progeny, collectri, ...).
    contrast_name : str --> Contrast row, "<compare>.vs.<reference>" (e.g. "KO.vs.WT").
    save_plot_dir : str | Path --> Folder for the barplot grid and the heatmap PNGs.
    enrich_name : str --> Name of the feature set (e.g. "hallmark"); used for keys,
        the feature column of the long table and file names.
    plot_bar : bool --> Draw and save the grid of barplots (one panel per celltype).
    n_cols : int --> Columns of the barplot grid.
    barplot_panel_size : tuple --> Width and height of each barplot panel.
    heatmap_figsize : tuple --> Heatmap figure size.
    category_map : dict | None --> Optional feature categories for the heatmap
        (e.g. from `LoadHallmarkCategories`).

    Returns
    -------
    ulm_long : DataFrame --> Long table (celltype, feature, score, padj).
    heatmap_df : DataFrame --> Score matrix drawn in the heatmap.
    """
    from sctools.plots import PlotSignificanceHeatmap

    compare_condition, normal_condition = contrast_name.split('.vs.')

    name_acts = f'{enrich_name}_acts'
    name_padj = f'{enrich_name}_padj'

    celltypes = list(pdata_by_celltype.keys())
    n_celltypes = len(celltypes)

    if plot_bar:
        n_rows = -(-n_celltypes // n_cols)  # ceiling division
        fig, _ = plt.subplots(
            n_rows, n_cols,
            figsize=(barplot_panel_size[0] * n_cols, barplot_panel_size[1] * n_rows),
        )
        axes = fig.axes
    else:
        axes = [None] * n_celltypes

    for ax, celltype in zip(axes, celltypes):
        logger.info("ULM: %s", celltype)
        hm_acts, hm_padj = RunULM(
            pdata_by_celltype[celltype]['data'],
            dataset,
            contrast_name=contrast_name,
            ax=ax,
            plot=False,
            title=celltype,
        )
        pdata_by_celltype[celltype][name_acts] = hm_acts
        pdata_by_celltype[celltype][name_padj] = hm_padj

    if plot_bar:
        # Hide the empty panels of the last grid row.
        for ax in axes[n_celltypes:]:
            ax.axis('off')

        fig.tight_layout()
        Path(save_plot_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{save_plot_dir}/ULM_barplots_{enrich_name}_grid.png", dpi=300, bbox_inches='tight')
        plt.show()

    ulm_long = MeltActsPadjToLong(pdata_by_celltype, name_acts, name_padj, contrast_name, feature_col=enrich_name)

    heatmap_df, padj_df, annot_df = PlotSignificanceHeatmap(
        ulm_long,
        x='celltype',
        y=enrich_name,
        value_col='score',
        pvalue_col='padj',
        padj_threshold=0.05,
        restrict_to_significant=True,
        title=f"{enrich_name.capitalize()} activities ({compare_condition} vs {normal_condition})\n(* = padj < 0.05)",
        figsize=heatmap_figsize,
        cmap="RdBu_r",
        center=0,
        cbar_label=f"{enrich_name.capitalize()} score",
        category_map=category_map,
        save=f"{save_plot_dir}/heatmap_{enrich_name}.png",
    )

    return ulm_long, heatmap_df


# Example:
# import decoupler as dc
# from sctools.functionalanalysis import LoadHallmarkCategories, ULMPlot
#
# hallmark = dc.op.hallmark(organism="mouse")
# ulm_long, heatmap_df = ULMPlot(
#     pdata_by_celltype,                 # {celltype: {"data": PseudoDESeq2 stat row, ...}}
#     hallmark,
#     contrast_name="KO.vs.WT",
#     save_plot_dir="figures/ULM",
#     enrich_name="hallmark",
#     category_map=LoadHallmarkCategories(),
# )
# ulm_long.to_csv("figures/ULM/ulm_hallmark_long.tsv", sep="\t", index=False)


def RunGSEAByCelltype(
    de_long: pd.DataFrame,
    net: pd.DataFrame,
    *,
    contrast_name: str = "KO.vs.WT",
    celltype_col: str = "celltype",
    gene_col: str = "gene_id",
    value_col: str = "stat",
    celltypes: Sequence[str] | None = None,
    times: int = 1000,
    seed: int = 42,
    tmin: int = 5,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Run decoupler GSEA per celltype on a long-format DE table.

    Genes are ranked by `value_col` inside each celltype (default "stat":
    the DESeq2 Wald statistic from `PseudoDESeq2`, or the signed MAST
    statistic from `sctools.mast.RunMAST`). Genes with NaN in `value_col`
    are dropped.

    `padj` is the Benjamini-Hochberg (BH) adjusted p-value, computed across
    the pathways of one celltype (not across celltypes).
    The `padj_method` column says "BH". It is not the Broad FDR q-value of
    gseapy prerank (NES null pooled across pathways).

    Permutation resolution: decoupler computes p as the fraction of null
    ES with the same sign as the observed ES that are at least as extreme,
    without a +1 correction. About half of the permutations have each sign,
    so the smallest non-zero p is about 2/times. When no permutation
    reaches the observed ES, p and padj are exactly 0. This is not an
    estimate: it only says p is below the resolution. A warning is logged
    when this happens.

    Choosing `times`: BH compares the p-value at rank i with (i/m) * alpha,
    so alpha/m is only the threshold for the smallest p-value (Benjamini
    and Hochberg, 1995). The number of permutations needed depends on how
    many pathways have small p-values, not on m alone. So do not fix
    `times` from the collection size. Run with one `times`, rerun with a
    larger one on the same input, and check that the significance calls
    are stable.

    Failed pathways: decoupler computes NES and p only from the permutations
    with the same sign as the observed ES. When no permutation has this
    sign, decoupler returns NES = p = inf, and its internal BH step fails.
    This happens when the ranking is very asymmetric (for example most
    genes with a negative statistic). For these pathways the observed ES is
    kept, NES, pvalue and padj are NaN, and `status` explains why. NaN means
    "not computable", not "no enrichment" and not "significant".
    BH is still computed over all pathways of the celltype: failed pathways
    enter the correction as p = 1, so the number of tests m does not shrink
    (conservative choice).

    Implementation: the ES, NES and raw p come from the same decoupler code
    as `dc.mt.gsea` (same gene filter, pruning, permutations and seed), but
    taken before its internal BH step. This uses the private functions
    `decoupler.mt._gsea._ridx` and `_stsgsea` (decoupler 2.0.x). For
    pathways with status "OK", results are identical to `dc.mt.gsea`.

    The output is long-format, ready for
    `sctools.plots.PlotSignificanceHeatmap(gsea_long, x=celltype_col,
    y="pathway", value_col="NES", pvalue_col="padj", ...)`.

    Parameters
    ----------
    de_long : long-format DE table, one row per (celltype, gene).
    net : decoupler network (e.g. dc.op.hallmark(organism="mouse")).
    contrast_name : "{compare_condition}.vs.{normal_condition}", same
        convention as `RunULM`. Used for the `direction` column.
    celltype_col, gene_col, value_col : columns of `de_long`.
    celltypes : celltypes to run. If None, all in `de_long` (order of appearance).
    times : number of permutations for the GSEA null distribution. See
        "Choosing `times`" above.
    seed : random seed for the permutations.
    tmin : minimum number of genes of a pathway present in the ranking.
    verbose : passed to the decoupler helpers.

    Returns
    -------
    DataFrame with columns: celltype_col, pathway, ES (observed, not
    normalized), NES, pvalue (permutation p), padj, padj_method, status,
    direction. `padj_method` is always "BH". `status` is "OK" or
    "no permutation with the ES sign" (see "Failed pathways").
    `direction` is compare_condition when NES > 0, normal_condition when
    NES < 0, NaN otherwise (including failed pathways).
    """
    import decoupler as dc
    from decoupler.mt._gsea import _ridx, _stsgsea
    from scipy.stats import false_discovery_control

    compare_condition, normal_condition = contrast_name.split(".vs.")

    if celltypes is None:
        celltypes = list(pd.unique(de_long[celltype_col]))

    ranked = de_long.dropna(subset=[value_col])

    results = []
    for celltype in celltypes:
        logger.info("GSEA: %s", celltype)
        data = PrepareULMInput(
            ranked,
            celltype,
            celltype_col=celltype_col,
            gene_col=gene_col,
            value_col=value_col,
            contrast_name=contrast_name,
        )
        # Same steps as dc.mt.gsea, stopped before its internal BH
        mat, _, genes = dc.pp.extract(data, verbose=verbose)
        pruned = dc.pp.prune(features=genes, net=net, tmin=tmin, verbose=verbose)
        pathways, cnct, starts, offsets = dc.pp.idxmat(
            features=genes, net=pruned, verbose=verbose
        )
        ridx = _ridx(times=int(times), nvar=genes.size, seed=int(seed))
        es, nes, pvalue = _stsgsea(
            row=np.asarray(mat[0], dtype=float),
            cnct=cnct, starts=starts, offsets=offsets, ridx=ridx,
        )

        # decoupler returns inf when no permutation has the sign of the observed ES
        failed = ~np.isfinite(pvalue)
        # BH over all pathways; failed ones count as p = 1 so m does not shrink
        padj = false_discovery_control(np.where(failed, 1.0, pvalue), method="bh")

        gsea_df = pd.DataFrame({
            celltype_col: celltype,
            "pathway": pathways,
            "ES": es,
            "NES": np.where(failed, np.nan, nes),
            "pvalue": np.where(failed, np.nan, pvalue),
            "padj": np.where(failed, np.nan, padj),
            "padj_method": "BH",
            "status": np.where(failed, "no permutation with the ES sign", "OK"),
        })
        results.append(gsea_df.sort_values("NES", ascending=False, na_position="last"))

    gsea_long = pd.concat(results, ignore_index=True)

    failed_rows = gsea_long.loc[gsea_long["status"] != "OK", [celltype_col, "pathway"]]
    if len(failed_rows):
        logger.warning(
            "GSEA: %d pathway(s) have no permutation with the sign of the "
            "observed ES, so NES, pvalue and padj are NaN (status column): %s. "
            "Check if the ranking of these celltypes is asymmetric.",
            len(failed_rows),
            ", ".join(f"{c}/{p}" for c, p in failed_rows.itertuples(index=False)),
        )

    # decoupler's permutation p-value has no +1 correction, so p (and padj)
    # is exactly 0 when no permutation reaches the observed ES, i.e. p is
    # below the resolution (about 2/times).
    n_zero = int((gsea_long["padj"] == 0).sum())
    if n_zero:
        logger.warning(
            "GSEA: %d result(s) have padj == 0 (no permutation out of times=%d "
            "reached the observed ES). This means p is below the permutation "
            "resolution (about 2/%d), not p = 0. Rerun with a larger `times` "
            "and check that the significance calls are stable.",
            n_zero, times, times,
        )

    gsea_long["direction"] = np.select(
        [gsea_long["NES"] > 0, gsea_long["NES"] < 0],
        [compare_condition, normal_condition],
        default=None,
    )
    return gsea_long


def _BuildFeatureToCategoryMap(category_map: dict, prefix: str = "") -> dict:
    """
    Invert a {category: [features]} dict into {feature: category}.

    Parameters
    ----------
    category_map : dict -> {category: list/tuple of features}.
    prefix : str -> optional prefix to strip, e.g. `prefix="HALLMARK_"` for
        MSigDB hallmark names. Both the prefixed and unprefixed forms of
        each feature get mapped, so lookups work regardless of which form
        your data uses. Leave empty (default) for feature sets with no such
        prefix convention (progeny pathways, collectri TFs, ...).
    """
    feature_to_category = {}

    for category, features in category_map.items():
        for feature in features:
            feature_clean = feature.replace(prefix, "") if prefix else feature
            feature_to_category[feature_clean] = category
            if prefix:
                feature_to_category[f"{prefix}{feature_clean}"] = category

    return feature_to_category


def GetGseaLeadingEdges(
    degs,
    gsea_results,
    net,
    *,
    celltype_col="celltype",
    gene_col="gene_id",
    value_col="stat",
    extra_cols=(),
    padj_threshold=0.05,
):
    """
    Extract leading-edge genes for significant GSEA results.

    degs : DataFrame --> Same gene-level statistics used in GSEA.
    gsea_results : DataFrame --> Output of RunGSEAByCelltype.
    net : DataFrame --> Same source-target network used in GSEA.
    celltype_col : str --> Cell-type column.
    gene_col : str --> Gene identifier column.
    value_col : str --> Ranking statistic column. Must be the same one used
        in the GSEA, so the leading edge matches the reported NES and padj.
    extra_cols : list of str --> Other columns of `degs` copied to the output
        (e.g. ["log2FoldChange"]). Not used for the ranking.
    padj_threshold : float --> Select pathways below this adjusted p-value.

    Returns
    -------
    DataFrame with one row per celltype, pathway and leading-edge gene.
    "NES" and "pathway_padj" come from the GSEA (same value for all genes of
    one pathway and celltype), not from the gene-level table.
    """
    import decoupler as dc

    extra_cols = list(extra_cols)
    missing = [c for c in extra_cols if c not in degs.columns]
    if missing:
        raise ValueError(
            f"extra_cols not found in degs: {missing}. Available: {list(degs.columns)}."
        )
    base_cols = [celltype_col, "pathway", "NES", "pathway_padj", gene_col, value_col]
    clash = [c for c in extra_cols if c in base_cols]
    if clash:
        raise ValueError(
            f"extra_cols {clash} clash with output columns {base_cols}. "
            "Rename them in degs first (e.g. NES -> gene_NES)."
        )

    columns = [*base_cols, *extra_cols]
    selected = gsea_results.loc[
        gsea_results["padj"] < padj_threshold
    ].copy()

    rows = []

    for celltype, pathways in selected.groupby(celltype_col, sort=False):
        # Keep the full ranking, not only significant DEGs.
        df = (
            degs.loc[
                degs[celltype_col] == celltype,
                [gene_col, value_col, *extra_cols],
            ]
            .dropna(subset=[gene_col, value_col])
            .set_index(gene_col)
        )

        if df.index.has_duplicates:
            raise ValueError(
                f"{celltype}: duplicated genes. Apply the same duplicate "
                "handling used to prepare the original GSEA input."
            )

        if not np.isfinite(df[value_col].to_numpy()).all():
            raise ValueError(f"{celltype}: the ranking contains infinite values.")

        for _, result in pathways.iterrows():
            fig, leading_genes = dc.pl.leading_edge(
                df,
                net=net,
                stat=value_col,
                name=result["pathway"],
                return_fig=True,
            )
            plt.close(fig)

            for gene in leading_genes:
                rows.append({
                    celltype_col: celltype,
                    "pathway": result["pathway"],
                    "NES": result["NES"],
                    "pathway_padj": result["padj"],
                    gene_col: gene,
                    value_col: df.at[gene, value_col],
                    **{c: df.at[gene, c] for c in extra_cols},
                })

    return pd.DataFrame(rows, columns=columns)


def PlotLeadingEdgeByCelltype(
    leading_edges,
    pathway,
    *,
    celltype_col="celltype",
    gene_col="gene_id",
    value_col="stat",
    padj_col="pathway_padj",
    padj_threshold=0.05,
    celltype_order=None,
    gene_order=None,
    min_pathways=1,
    show_nes=True,
    xtick_rotation=0,
    cmap="RdBu_r",
    vmax=None,
    figsize=None,
    save=None,
):
    """
    Plot aligned leading-edge heatmaps for one or more pathways.

    leading_edges : DataFrame --> Output of GetGseaLeadingEdges.
    pathway : str | list[str] --> Exact pathway names.
    celltype_col : str --> Cell-type column.
    gene_col : str --> Gene identifier column.
    value_col : str --> Statistic used for colors.
    padj_col : str --> Pathway (GSEA) adjusted p-value column, used to select
        the pathway-celltype pairs. Use "padj" for tables saved before this
        column was renamed.
    padj_threshold : float --> Select significant pathway-celltype pairs.
    celltype_order : list | None --> Optional cell-type order.
    gene_order : list | None --> Optional order/subset of displayed genes.
    min_pathways : int --> Keep genes in the leading edge of at least this
        many plotted pathways (in any celltype). 1 keeps all genes.
    show_nes : bool --> Add the pathway NES to each cell-type label.
    xtick_rotation : float --> Angle of the cell-type labels (e.g. 0 or 45).
    cmap : str --> Diverging colormap.
    vmax : float | None --> Symmetric color limit; automatic if None.
    figsize : tuple | None --> Figure width and height.
    save : str | None --> Optional output image path.

    Returns
    -------
    fig, axes, matrices
        Axes and plotted matrices are dictionaries keyed by pathway.
    """
    import textwrap

    import seaborn as sns
    from matplotlib.patches import Patch

    # Mid gray, darker than the white center of the diverging colormap
    missing_color = "#bdbdbd"

    pathways = [pathway] if isinstance(pathway, str) else list(pathway)
    pathways = list(dict.fromkeys(pathways))
    if not pathways:
        raise ValueError("Provide at least one pathway.")

    if padj_col not in leading_edges.columns:
        raise ValueError(
            f"padj_col='{padj_col}' not found. Available: {list(leading_edges.columns)}."
        )

    df = leading_edges.loc[
        leading_edges["pathway"].isin(pathways)
        & leading_edges[padj_col].lt(padj_threshold)
    ].copy()

    # Plot only pathways with significant leading edges; report the others.
    missing = [p for p in pathways if p not in df["pathway"].values]
    if missing:
        print(f"No significant leading edges (padj < {padj_threshold}), not plotted: {missing}")
    pathways = [p for p in pathways if p not in missing]
    if not pathways:
        raise ValueError("None of the given pathways has significant leading edges.")

    keys = ["pathway", celltype_col, gene_col]
    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicated pathway-celltype-gene rows. "
            "Select a single contrast before plotting."
        )

    if not np.isfinite(df[value_col].to_numpy(dtype=float)).all():
        raise ValueError(f"'{value_col}' contains missing or infinite values.")

    # Use the same gene rows in every panel.
    if gene_order is None:
        gene_order = (
            df.groupby(gene_col, sort=False)
            .size()
            .sort_values(ascending=False, kind="stable")
            .index.tolist()
        )
    else:
        gene_order = list(dict.fromkeys(gene_order))
        gene_order = [g for g in gene_order if g in set(df[gene_col])]

    if min_pathways < 1:
        raise ValueError("'min_pathways' must be >= 1.")

    # Keep genes shared by at least `min_pathways` of the plotted pathways.
    n_pathways = df.groupby(gene_col)["pathway"].nunique()
    gene_order = [g for g in gene_order if n_pathways[g] >= min_pathways]

    if not gene_order:
        raise ValueError(
            f"No leading-edge genes remain for plotting (min_pathways={min_pathways}, "
            f"{len(pathways)} pathway(s) plotted)."
        )

    matrices = {}
    labels = {}

    for name in pathways:
        sub = df.loc[df["pathway"].eq(name)]
        significant_types = sub[celltype_col].drop_duplicates().tolist()

        if celltype_order is None:
            celltypes = significant_types
        else:
            celltypes = [
                ct for ct in celltype_order if ct in significant_types
            ]
            celltypes += [
                ct for ct in significant_types if ct not in celltypes
            ]

        matrix = sub.pivot(
            index=gene_col,
            columns=celltype_col,
            values=value_col,
        ).reindex(index=gene_order, columns=celltypes)

        matrices[name] = matrix

        if show_nes:
            nes = sub.groupby(celltype_col, observed=True)["NES"].first()
            labels[name] = [f"{ct}\nNES={nes.loc[ct]:.2f}" for ct in celltypes]
        else:
            labels[name] = celltypes

    # One symmetric color scale for all panels.
    displayed = np.concatenate([
        matrix.to_numpy(dtype=float).ravel()
        for matrix in matrices.values()
    ])
    finite = displayed[np.isfinite(displayed)]

    if not finite.size:
        raise ValueError("No values remain for the selected genes.")

    limit = float(np.abs(finite).max()) if vmax is None else float(vmax)
    if limit < 0 or not np.isfinite(limit):
        raise ValueError("'vmax' must be finite and non-negative.")
    limit = limit or 1.0

    widths = [max(2, matrices[p].shape[1]) for p in pathways]

    if figsize is None:
        figsize = (
            max(6, 1.05 * sum(widths) + 2.5),
            max(4, 0.25 * len(gene_order) + 2.5),
        )

    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(
        1,
        len(pathways) + 1,
        width_ratios=widths + [0.25],
        wspace=0.08,
    )

    axes = {}
    first_ax = None

    for i, name in enumerate(pathways):
        ax = fig.add_subplot(grid[0, i], sharey=first_ax)
        if first_ax is None:
            first_ax = ax
        axes[name] = ax
        # Masked cells (gene not in this leading edge) show the axes background
        ax.set_facecolor(missing_color)

        sns.heatmap(
            matrices[name],
            mask=matrices[name].isna(),
            cmap=cmap,
            center=0,
            vmin=-limit,
            vmax=limit,
            linewidths=0.35,
            linecolor="#dddddd",
            cbar=False,
            xticklabels=labels[name],
            yticklabels=True,
            ax=ax,
        )

        # Wrap long names to the panel width (about 10 characters per column)
        ax.set_title(
            textwrap.fill(name.replace("_", " "), width=10 * widths[i]),
            fontsize=11,
        )
        ax.set_xlabel(celltype_col)
        ax.set_ylabel("Leading-edge genes" if i == 0 else "")
        # Angled labels are anchored at their right end, so they end under their column
        plt.setp(
            ax.get_xticklabels(),
            rotation=xtick_rotation,
            ha="right" if xtick_rotation else "center",
            rotation_mode="anchor",
        )
        ax.tick_params(
            axis="y",
            rotation=0,
            labelsize=9,
            labelleft=(i == 0),
            left=(i == 0),
        )

    cax = fig.add_subplot(grid[0, -1])
    fig.colorbar(
        first_ax.collections[0],
        cax=cax,
        label=value_col,
    )
    # Legend sits just above the colorbar, so it never overlaps the suptitle.
    # Left-aligned, so the extra width goes to the right figure margin.
    cax.legend(
        handles=[Patch(facecolor=missing_color, edgecolor="#dddddd", label="not in leading edge")],
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        frameon=False,
    )

    # Second title line states the gene filter, so each figure says what it shows
    if min_pathways == 1:
        gene_note = "All leading-edge genes"
    else:
        gene_note = f"Genes in the leading edge of at least {min_pathways} plotted pathways"
    fig.suptitle(
        f"Leading edges | GSEA adjusted p < {padj_threshold}\n{gene_note}",
        fontsize=13,
    )

    if save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")

    plt.show()
    return fig, axes, matrices


##################################################
# The functions below build two levels of enrichment summary on top of a
# tidy per-feature table (e.g. MeltActsPadjToLong's output):
#   BuildSignificantFeatureTable -> one row per significant (celltype,
#     feature) hit, with a "category" (from category_map) and "direction"
#     (increased/decreased in compare_condition) column added.
#   SummarizeFeatureCategories -> one row per (celltype, category), built
#     on top of that -- counts, mean score, dominant direction. Answers
#     "which functional categories change most, and in which direction,
#     per celltype" without reading the heatmap feature by feature.


def BuildSignificantFeatureTable(
    long_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
    celltype_col: str = "celltype",
    value_col: str = "score",
    pvalue_col: str = "padj",
    category_map: dict | None = None,
    category_prefix: str = "",
    padj_threshold: float = 0.05,
    contrast_name: str = "KO.vs.WT",
) -> pd.DataFrame:
    """
    Restrict a long-format ULM/enrichment table (e.g. from
    `MeltActsPadjToLong`) to significant hits, and add `category` and
    `direction` columns.

    Parameters
    ----------
    long_df : long-format table, e.g. `MeltActsPadjToLong`'s output.
    feature_col, celltype_col, value_col, pvalue_col : column names in `long_df`.
    category_map, category_prefix : passed to `_BuildFeatureToCategoryMap`
        if `category_map` is given; features not found get "uncategorized".
    padj_threshold : float -> cutoff applied to `pvalue_col`.
    contrast_name : str -> formatted as "{compare_condition}.vs.{normal_condition}"
        (matches `PseudoDESeq2`'s `data` naming). The "compare_condition"
        half labels the "direction" column (e.g. "increased_in_ANTIB") --
        not tied to any specific condition names.
    """
    compare_condition = contrast_name.split(".vs.")[0]
    direction_up = f"increased_in_{compare_condition}"
    direction_down = f"decreased_in_{compare_condition}"

    feature_to_category = (
        _BuildFeatureToCategoryMap(category_map, prefix=category_prefix)
        if category_map is not None
        else {}
    )

    df = long_df.dropna(subset=[value_col, pvalue_col])
    df = df[df[pvalue_col] < padj_threshold].copy()

    if df.empty:
        return df

    df["category"] = df[feature_col].map(feature_to_category).fillna("uncategorized")
    df["direction"] = np.where(df[value_col] > 0, direction_up, direction_down)
    df["contrast"] = contrast_name

    return df.sort_values(
        [celltype_col, "category", "direction", pvalue_col, value_col],
        ascending=[True, True, True, True, False],
    )


def SummarizeFeatureCategories(
    significant_long_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
    celltype_col: str = "celltype",
    value_col: str = "score",
    pvalue_col: str = "padj",
    category_map: dict | None = None,
) -> pd.DataFrame:
    """
    Per-celltype/category summary (counts, mean/median score, dominant
    direction) from `BuildSignificantFeatureTable`'s output.

    "up"/"down" are resolved from whichever `significant_long_df["direction"]`
    values are actually present (e.g. "increased_in_ANTIB"/
    "decreased_in_ANTIB") -- not hardcoded to any specific condition name.

    category_map : optional {category: [features]}, used to compute
        fraction-of-category-significant columns.
    """
    df = significant_long_df

    if df.empty:
        return pd.DataFrame()

    directions = [d for d in df["direction"].unique() if d != "mixed"]
    direction_up = next((d for d in directions if d.startswith("increased_in_")), "increased")
    direction_down = next((d for d in directions if d.startswith("decreased_in_")), "decreased")

    def _features_with_direction(idx, direction):
        matches = df.loc[idx, "direction"].eq(direction)
        return "; ".join(sorted(df.loc[idx[matches], feature_col].unique()))

    summary = df.groupby([celltype_col, "category"]).agg(
        n_significant_features=(feature_col, "nunique"),
        n_up=("direction", lambda x: (x == direction_up).sum()),
        n_down=("direction", lambda x: (x == direction_down).sum()),
        mean_score=(value_col, "mean"),
        median_score=(value_col, "median"),
        min_padj=(pvalue_col, "min"),
        features_up=(feature_col, lambda x: _features_with_direction(x.index, direction_up)),
        features_down=(feature_col, lambda x: _features_with_direction(x.index, direction_down)),
    ).reset_index()

    summary["dominant_direction"] = np.select(
        [summary["n_up"] > summary["n_down"], summary["n_down"] > summary["n_up"]],
        [direction_up, direction_down],
        default="mixed",
    )

    if category_map is not None:
        category_size = {category: len(set(features)) for category, features in category_map.items()}

        summary["n_total_features_in_category"] = summary["category"].map(category_size).fillna(np.nan)
        summary["fraction_significant"] = summary["n_significant_features"] / summary["n_total_features_in_category"]
        summary["fraction_up"] = summary["n_up"] / summary["n_total_features_in_category"]
        summary["fraction_down"] = summary["n_down"] / summary["n_total_features_in_category"]

    return summary.sort_values([celltype_col, "dominant_direction", "category"])

#################################################################


#####################################################################
#### Over-representation analysis (ORA)


def RunOra(
    gene_list: Sequence[str],
    net: pd.DataFrame,
    background: Sequence[str],
    *,
    min_size: int = 15,
    max_size: int = 500,
) -> pd.DataFrame:
    """
    Over-representation analysis (one-sided hypergeometric test) of one gene list.

    Runs offline on any decoupler-style network with `source` (term) and
    `target` (gene) columns, e.g. `LoadMSigDBCollection("go.bp", organism="mouse")`.
    Call it once per gene list (e.g. up and down DEGs of one celltype).

    Ported from `RunEnrichr` (01.scRNA_CODES/gseapy_ORA.ipynb) with three fixes:
    - Gene names are matched as given. The old `.capitalize()` changed names
      like H2-Ab1 -> H2-ab1 and mt-Nd1 -> Mt-nd1, so they did not match the
      data. Use a collection of the same organism as the data (the native
      mouse MSigDB GMTs use mouse symbols).
    - The old `Overlap` was "k/n" (n = list size). Here the overlap is given
      as `n_genes` (k) and `term_size` (K), i.e. Enrichr's "k/K".
    - `background` is required. For DEGs, use the genes tested in the DE
      (e.g. the genes of that celltype in the DE table), not all genes of
      adata. Otherwise general terms of the tissue look enriched only because
      their genes are expressed there.

    Test: universe = background genes present in at least one term of `net`
    (N genes). List = gene_list genes in the universe (n genes). For each term,
    K = term genes in the universe, k = list genes in the term, and
    p = P(X >= k) with X ~ Hypergeometric(N, K, n). Terms with K outside
    [min_size, max_size] are not tested. padj is Benjamini-Hochberg across all
    tested terms, including those with k = 0.

    Parameters
    ----------
    gene_list : genes to test (e.g. DEGs up in one celltype). Every gene must
        be in `background`.
    net : DataFrame with `source` and `target` columns.
    background : genes that could enter `gene_list` (the tested genes).
    min_size, max_size : allowed term size K, counted inside the universe.

    Returns
    -------
    DataFrame, one row per tested term, sorted by pvalue:
        term, n_genes (k), term_size (K), fold_enrichment ((k/n) / (K/N)),
        pvalue, padj, genes (list genes in the term, separated by ";").
    """
    from scipy.stats import false_discovery_control, hypergeom

    if not 1 <= min_size <= max_size:
        raise ValueError("Expected 1 <= min_size <= max_size.")
    missing_cols = [c for c in ("source", "target") if c not in net.columns]
    if missing_cols:
        raise KeyError(f"net has no columns {missing_cols}. Available: {list(net.columns)}.")

    background = set(background)
    genes = set(gene_list)
    if not genes:
        raise ValueError("gene_list is empty.")
    not_in_background = genes - background
    if not_in_background:
        raise ValueError(
            f"{len(not_in_background)} gene(s) of gene_list are not in background, "
            f"e.g. {sorted(not_in_background)[:5]}. The background must contain "
            "every gene that could enter the list (the tested genes)."
        )

    # Universe: background genes annotated in at least one term.
    net = net.loc[net["target"].isin(background), ["source", "target"]].drop_duplicates()
    universe = set(net["target"])
    hits = genes & universe
    if not hits:
        raise ValueError(
            "No gene of gene_list is annotated in net. Check that gene names "
            "and organism match the collection."
        )
    logger.info(
        "ORA: %d of %d list genes are annotated (universe: %d genes).",
        len(hits), len(genes), len(universe),
    )

    # Term size K inside the universe, then the size filter.
    term_size = net.groupby("source")["target"].size()
    term_size = term_size[term_size.between(min_size, max_size)]
    if term_size.empty:
        raise ValueError(f"No term has between {min_size} and {max_size} genes in the universe.")

    in_list = net.loc[net["source"].isin(term_size.index) & net["target"].isin(hits)]
    n_genes = in_list.groupby("source").size().reindex(term_size.index, fill_value=0)
    hit_genes = (
        in_list.groupby("source")["target"]
        .agg(lambda g: ";".join(sorted(g)))
        .reindex(term_size.index, fill_value="")
    )

    N, n = len(universe), len(hits)
    # sf(k - 1) = P(X >= k)
    pvalue = hypergeom.sf(n_genes.to_numpy() - 1, N, term_size.to_numpy(), n)

    res = pd.DataFrame({
        "term": term_size.index,
        "n_genes": n_genes.to_numpy(),
        "term_size": term_size.to_numpy(),
        "fold_enrichment": (n_genes.to_numpy() / n) / (term_size.to_numpy() / N),
        "pvalue": pvalue,
        "padj": false_discovery_control(pvalue, method="bh"),
        "genes": hit_genes.to_numpy(),
    })
    return res.sort_values(["pvalue", "n_genes"], ascending=[True, False]).reset_index(drop=True)


def OraGeneTermTables(
    ora_results: pd.DataFrame,
    padj_threshold: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Gene-to-term tables from the significant terms of `RunOra`
    (e.g. to build a network in Cytoscape).

    Returns
    -------
    gene_to_terms : one row per gene, with its significant terms joined by "; ".
    gene_term_matrix : genes x terms, 1 if the gene is in the term, else 0.
    Both are empty if no term has padj < padj_threshold.
    """
    sig = ora_results.loc[
        (ora_results["padj"] < padj_threshold) & (ora_results["n_genes"] > 0),
        ["term", "genes"],
    ]
    exploded = sig.assign(gene=sig["genes"].str.split(";")).explode("gene")

    gene_to_terms = (
        exploded.groupby("gene")["term"].agg("; ".join).reset_index(name="terms")
    )
    gene_term_matrix = pd.crosstab(exploded["gene"], exploded["term"]).clip(upper=1)
    gene_term_matrix.columns.name = None
    return gene_to_terms, gene_term_matrix


def PlotOraBarplot(
    ora_results: pd.DataFrame,
    *,
    padj_threshold: float = 0.05,
    top_n: int | None = 20,
    title: str = "",
    color_scheme: str = "red",
    max_label_len: int = 55,
    n_lines: int = 2,
    width: float = 28,
    row_height: float = 0.55,
    save: str | Path | None = None,
) -> tuple[Figure, Axes] | tuple[None, None]:
    """
    Bar plot of significant ORA terms, with the list genes written in each bar.

    Ported from `PlotGProfilerBarplot` (01.scRNA_CODES/gseapy_ORA.ipynb).
    Bar length = `n_genes`, color = -log10(padj). Terms are sorted by
    `n_genes` (as in the original), and `top_n` keeps the terms with most
    genes, not the most significant ones.

    Parameters
    ----------
    ora_results : output of `RunOra`. Only terms with padj < padj_threshold are shown.
    top_n : number of terms to show. None shows all significant terms.
    color_scheme : "red" (e.g. up genes) or "blue" (e.g. down genes).
    max_label_len : longer term names are cut with "…".
    n_lines : 2 or 3 lines of gene names inside each bar.
    width, row_height : figure width and height per bar, in inches.
    save : optional output path.

    Returns
    -------
    fig, ax. (None, None) if no term passes the threshold.
    """
    import matplotlib
    import matplotlib.colors as mcolors

    cmaps = {"red": "Reds", "blue": "Blues"}
    if color_scheme not in cmaps:
        raise ValueError(f"color_scheme must be one of {list(cmaps)}, got {color_scheme!r}.")
    if n_lines not in (2, 3):
        raise ValueError(f"n_lines must be 2 or 3, got {n_lines}.")

    dat = ora_results.loc[ora_results["padj"] < padj_threshold].copy()
    if dat.empty:
        logger.warning("PlotOraBarplot: no term with padj < %s.", padj_threshold)
        return None, None

    dat["score"] = -np.log10(dat["padj"].clip(lower=np.finfo(float).tiny))
    dat = dat.sort_values("n_genes", ascending=False)
    if top_n:
        dat = dat.head(top_n)
    labels = [
        t if len(t) <= max_label_len else t[: max_label_len - 1] + "…"
        for t in dat["term"].astype(str)
    ]

    # Light end of the colormap removed, so small values are still visible.
    base = matplotlib.colormaps[cmaps[color_scheme]]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        f"{cmaps[color_scheme]}_trunc", base(np.linspace(0.25, 1.0, 256))
    )
    norm = plt.Normalize(vmin=dat["score"].min(), vmax=dat["score"].max())

    y = np.arange(len(dat))
    fig, ax = plt.subplots(figsize=(width, max(3.0, row_height * len(dat) + 1.4)), dpi=160)
    bars = ax.barh(y, dat["n_genes"], color=cmap(norm(dat["score"].to_numpy())), edgecolor="none")

    # Gene names inside each bar, split in n_lines balanced lines.
    for bar, genes, score in zip(bars, dat["genes"], dat["score"]):
        genes = genes.split(";")
        parts = np.array_split(genes, n_lines)
        text = "\n".join(", ".join(p) for p in parts if len(p))
        ax.text(
            0.3, bar.get_y() + bar.get_height() / 2, text,
            va="center", ha="left", fontsize=7, alpha=0.9, linespacing=1.2,
            color="white" if norm(score) > 0.5 else "black",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("N GENES")
    ax.set_xlim(0, dat["n_genes"].max() * 1.05)
    ax.grid(axis="x", linestyle=":", alpha=0.25)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02).set_label(r"$-\log_{10}(p_{\mathrm{adj}})$")

    fig.suptitle(title, y=0.91, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if save is not None:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=300, bbox_inches="tight")
    return fig, ax


#####################################################################
#### Gene profile correlation (target gene vs all genes, across stages)


def _ToDense(matrix) -> np.ndarray:
    """Convert a sparse or dense matrix into a NumPy array."""

    if sparse.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)


def _ProfileZScore(values: pd.Series) -> pd.Series:
    """Calculate a z-score across maturation stages."""

    values = values.astype(float)
    valid = values.notna()

    result = pd.Series(np.nan, index=values.index)

    if valid.sum() < 2:
        return result

    standard_deviation = values.loc[valid].std(ddof=0)

    if not np.isfinite(standard_deviation) or np.isclose(standard_deviation, 0):
        return result

    result.loc[valid] = (values.loc[valid] - values.loc[valid].mean()) / standard_deviation

    return result


def _AdjustPValuesBH(pvalues: Sequence[float]) -> np.ndarray:
    """Adjust p-values using the Benjamini-Hochberg method."""

    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(pvalues), np.nan)

    valid = np.isfinite(pvalues)

    if valid.sum() == 0:
        return adjusted

    valid_pvalues = pvalues[valid]
    order = np.argsort(valid_pvalues)

    ordered_pvalues = valid_pvalues[order]
    n_tests = len(ordered_pvalues)

    ordered_adjusted = ordered_pvalues * n_tests / np.arange(1, n_tests + 1)
    ordered_adjusted = np.minimum.accumulate(ordered_adjusted[::-1])[::-1]
    ordered_adjusted = np.clip(ordered_adjusted, 0, 1)

    valid_adjusted = np.empty(n_tests, dtype=float)
    valid_adjusted[order] = ordered_adjusted
    adjusted[valid] = valid_adjusted

    return adjusted


def SummarizePseudobulkExpression(
    pdata: AnnData,
    genes: str | Sequence[str],
    *,
    sample_col: str = "sample",
    stage_col: str = "celltype",
    condition_col: str = "condition",
    counts_layer: str = "counts",
    cell_count_col: str = "psbulk_cells",
    stage_order: Sequence[str] | None = None,
    min_cells: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate log2(CPM + 1) pseudobulk expression.

    A profile z-score is calculated independently for each biological
    sample and gene across maturation stages.
    """

    # Convert one gene name into a list.
    if isinstance(genes, str):
        genes = [genes]
    else:
        genes = list(genes)

    if not genes:
        raise ValueError("At least one gene must be provided.")

    # Check requested genes.
    missing_genes = [gene for gene in genes if gene not in pdata.var_names]

    if missing_genes:
        raise KeyError(f"Genes not found: {missing_genes}")

    # Check required metadata.
    required_columns = [sample_col, stage_col, condition_col, cell_count_col]

    missing_columns = [column for column in required_columns if column not in pdata.obs.columns]

    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    if counts_layer not in pdata.layers:
        raise KeyError(f"Layer {counts_layer!r} was not found.")

    # Copy pseudobulk metadata.
    metadata = pdata.obs[required_columns].copy()
    metadata["_row"] = np.arange(pdata.n_obs)

    # Keep and order the requested stages.
    if stage_order is not None:
        stage_order = list(stage_order)

        metadata = metadata.loc[metadata[stage_col].isin(stage_order)].copy()
        metadata[stage_col] = pd.Categorical(metadata[stage_col], categories=stage_order, ordered=True)

    # Check for duplicated pseudobulks.
    duplicated = metadata.duplicated([sample_col, condition_col, stage_col], keep=False)

    if duplicated.any():
        raise ValueError(
            "More than one pseudobulk was found for the same sample, condition and maturation stage."
        )

    # Select pseudobulk counts.
    row_positions = metadata["_row"].to_numpy(dtype=int)
    count_matrix = pdata.layers[counts_layer][row_positions]

    # Calculate library sizes.
    library_sizes = np.asarray(count_matrix.sum(axis=1)).ravel().astype(float)
    metadata["library_size"] = library_sizes

    # Mark valid pseudobulks.
    metadata["included"] = metadata[cell_count_col].ge(min_cells) & metadata["library_size"].gt(0)

    # Extract counts for selected genes.
    gene_positions = pdata.var_names.get_indexer(genes)
    gene_counts = _ToDense(count_matrix[:, gene_positions]).astype(float)

    # Calculate CPM.
    cpm = np.divide(
        gene_counts,
        library_sizes[:, None],
        out=np.full(gene_counts.shape, np.nan, dtype=float),
        where=library_sizes[:, None] > 0,
    ) * 1_000_000

    # Transform expression.
    expression = np.log2(cpm + 1)

    # Create a long-format table.
    gene_tables = []

    for position, gene in enumerate(genes):
        gene_table = metadata.copy()
        gene_table["gene"] = gene
        gene_table["gene_count"] = gene_counts[:, position]
        gene_table["cpm"] = cpm[:, position]
        gene_table["expression"] = expression[:, position]
        gene_tables.append(gene_table)

    sample_table = pd.concat(gene_tables, ignore_index=True)

    # Remove expression values from invalid pseudobulks.
    sample_table.loc[~sample_table["included"], ["cpm", "expression"]] = np.nan

    # Calculate one standardized profile per sample and gene.
    sample_table["profile_zscore"] = (
        sample_table
        .groupby([sample_col, condition_col, "gene"], observed=True, sort=False)["expression"]
        .transform(_ProfileZScore)
    )

    # Summarize biological samples.
    summary_table = (
        sample_table.loc[sample_table["included"]]
        .groupby([condition_col, stage_col, "gene"], observed=True, sort=False)
        .agg(
            n_samples=(sample_col, "nunique"),
            mean_expression=("expression", "mean"),
            sd_expression=("expression", "std"),
            mean_profile_zscore=("profile_zscore", "mean"),
            sd_profile_zscore=("profile_zscore", "std"),
            total_cells=(cell_count_col, "sum"),
        )
        .reset_index()
    )

    return sample_table, summary_table


def PlotPseudobulkExpression(
    sample_table: pd.DataFrame,
    summary_table: pd.DataFrame,
    *,
    genes: str | Sequence[str],
    conditions: str | Sequence[str] | None = None,
    sample_col: str = "sample",
    stage_col: str = "celltype",
    condition_col: str = "condition",
    stage_order: Sequence[str] | None = None,
    scale: str = "expression",
    show_samples: bool = True,
    palette: dict | None = None,
    title: str | None = None,
    out_figure: str | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot mean pseudobulk expression with standard-deviation error bars.

    Points represent individual biological samples.
    """

    # Convert genes into a list.
    if isinstance(genes, str):
        genes = [genes]
    else:
        genes = list(genes)

    # Select conditions.
    if conditions is None:
        conditions = list(pd.unique(summary_table[condition_col]))
    elif isinstance(conditions, str):
        conditions = [conditions]
    else:
        conditions = list(conditions)

    # Multiple genes are plotted one condition at a time.
    if len(genes) > 1 and len(conditions) > 1:
        raise ValueError("Select only one condition when plotting multiple genes.")

    # Define stage order.
    if stage_order is None:
        stage_order = list(pd.unique(summary_table[stage_col]))
    else:
        stage_order = list(stage_order)

    # Select plotted values.
    if scale == "expression":
        sample_value = "expression"
        mean_value = "mean_expression"
        sd_value = "sd_expression"
        ylabel = "log2(CPM + 1)"
    elif scale == "zscore":
        sample_value = "profile_zscore"
        mean_value = "mean_profile_zscore"
        sd_value = "sd_profile_zscore"
        ylabel = "Profile z-score"
    else:
        raise ValueError("`scale` must be 'expression' or 'zscore'.")

    # Create the figure.
    if ax is None:
        figure, ax = plt.subplots(figsize=(7, 5))
    else:
        figure = ax.figure

    x_positions = np.arange(len(stage_order))
    series = [(gene, condition) for gene in genes for condition in conditions]

    # Separate series slightly on the x-axis.
    if len(series) == 1:
        offsets = np.array([0.0])
    else:
        offsets = np.linspace(-0.08, 0.08, len(series))

    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Color by condition for one gene. Color by gene for multiple genes.
    color_groups = conditions if len(genes) == 1 else genes

    colors = {
        group: (
            palette[group] if palette is not None and group in palette
            else default_colors[index % len(default_colors)]
        )
        for index, group in enumerate(color_groups)
    }

    # Plot each gene-condition combination.
    for (gene, condition), offset in zip(series, offsets):
        sample_mask = (
            sample_table["gene"].eq(gene)
            & sample_table[condition_col].eq(condition)
            & sample_table["included"]
        )
        summary_mask = summary_table["gene"].eq(gene) & summary_table[condition_col].eq(condition)

        gene_samples = sample_table.loc[sample_mask]
        gene_summary = summary_table.loc[summary_mask].set_index(stage_col).reindex(stage_order)

        if gene_summary.empty or gene_summary[mean_value].isna().all():
            continue

        color_key = condition if len(genes) == 1 else gene
        color = colors[color_key]
        label = str(condition) if len(genes) == 1 else gene

        means = gene_summary[mean_value].to_numpy(dtype=float)
        standard_deviations = gene_summary[sd_value].fillna(0).to_numpy(dtype=float)

        # Plot mean +/- SD.
        ax.errorbar(
            x_positions + offset,
            means,
            yerr=standard_deviations,
            color=color,
            marker="o",
            linewidth=2,
            capsize=4,
            label=label,
            zorder=3,
        )

        # Plot individual biological samples.
        if show_samples:
            for stage_index, stage in enumerate(stage_order):
                values = gene_samples.loc[gene_samples[stage_col].eq(stage), sample_value].dropna()

                if values.empty:
                    continue

                point_offsets = np.linspace(-0.02, 0.02, len(values))

                ax.scatter(
                    x_positions[stage_index] + offset + point_offsets,
                    values,
                    color=color,
                    s=25,
                    alpha=0.7,
                    zorder=4,
                )

    # Format the plot.
    ax.set_xticks(x_positions)
    ax.set_xticklabels(stage_order)
    ax.set_xlabel("Maturation stage")
    ax.set_ylabel(ylabel)

    if scale == "zscore":
        ax.axhline(0, color="gray", linewidth=1, alpha=0.5)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    if title is not None:
        ax.set_title(title)

    if len(series) > 1:
        ax.legend(frameon=False)

    figure.tight_layout()

    if out_figure is not None:
        figure.savefig(out_figure, dpi=500, bbox_inches="tight")

    return figure, ax


def _CenteredUnitProfiles(
    expression: np.ndarray, target_position: int
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """
    Center each gene's profile and rescale it to unit length.

    Their dot product is then equivalent to a Pearson correlation. Returns
    `target_unit=None` when the target gene's profile has no variance in
    this profile (e.g. a single sample, all identical values).
    """

    centered_genes = expression - expression.mean(axis=0)
    gene_norms = np.sqrt(np.sum(centered_genes**2, axis=0))

    gene_units = np.divide(
        centered_genes,
        gene_norms[None, :],
        out=np.zeros_like(centered_genes, dtype=float),
        where=gene_norms[None, :] > 0,
    )

    target_values = expression[:, target_position]
    centered_target = target_values - target_values.mean()
    target_norm = np.sqrt(np.sum(centered_target**2))

    if not np.isfinite(target_norm) or np.isclose(target_norm, 0):
        return None, gene_units, gene_norms

    target_unit = centered_target / target_norm

    return target_unit, gene_units, gene_norms


def _CombineFisherZ(
    rho_matrix: np.ndarray,
    valid_matrix: np.ndarray,
    weights: np.ndarray,
    n_vars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine per-sample correlations into one Fisher-z-weighted profile per gene.

    Returns `(combined_rho, combined_z, weight_sum, pvalues)`, the last being
    an approximate two-sided p-value from the combined Fisher z.
    """

    clipped_rho = np.clip(rho_matrix, -0.999999, 0.999999)
    fisher_z = np.arctanh(clipped_rho)

    weight_matrix = valid_matrix * weights[:, None]
    weight_sum = weight_matrix.sum(axis=0)

    combined_z = np.divide(
        np.sum(np.where(valid_matrix, fisher_z * weights[:, None], 0), axis=0),
        weight_sum,
        out=np.full(n_vars, np.nan),
        where=weight_sum > 0,
    )

    combined_rho = np.tanh(combined_z)

    standard_error = np.divide(
        1, np.sqrt(weight_sum),
        out=np.full(n_vars, np.nan),
        where=weight_sum > 0,
    )

    z_statistic = np.divide(
        combined_z, standard_error,
        out=np.full(n_vars, np.nan),
        where=standard_error > 0,
    )

    pvalues = 2 * norm.sf(np.abs(z_statistic))

    return combined_rho, combined_z, weight_sum, pvalues


def _PermutationPValues(
    samples: list[dict],
    keep_positions: np.ndarray,
    combined_rho: np.ndarray,
    weight_sum: np.ndarray,
    n_permutations: int,
    permutation_batch_size: int,
    rng: np.random.Generator,
    n_vars: int,
    unit_key: str = "n_stages",
) -> np.ndarray:
    """
    Calculate empirical two-sided permutation p-values for the kept genes.

    Independently permutes the target-gene profile's unit order (e.g. stages,
    or cells) within each sample, `unit_key` naming which key in `samples`
    holds that sample's profile length.
    """

    permutation_pvalues = np.full(n_vars, np.nan)

    if n_permutations <= 0 or len(keep_positions) == 0:
        return permutation_pvalues

    observed_absolute = np.abs(combined_rho[keep_positions])
    extreme_counts = np.zeros(len(keep_positions), dtype=int)
    keep_weight_sum = weight_sum[keep_positions]

    completed = 0

    while completed < n_permutations:
        current_batch = min(permutation_batch_size, n_permutations - completed)

        permutation_z_sum = np.zeros((current_batch, len(keep_positions)), dtype=float)

        for sample in samples:
            n_units = sample[unit_key]

            # Generate independent random permutations of the profile order.
            permutation_indices = np.argsort(
                rng.random((current_batch, n_units)), axis=1
            )

            permuted_target = sample["target_unit"][permutation_indices]
            permuted_rho = permuted_target @ sample["gene_units"][:, keep_positions]

            sample_valid = sample["valid"][keep_positions]

            if not sample_valid.any():
                continue

            permutation_z_sum[:, sample_valid] += sample["weight"] * np.arctanh(
                np.clip(permuted_rho[:, sample_valid], -0.999999, 0.999999)
            )

        permutation_combined_rho = np.tanh(permutation_z_sum / keep_weight_sum[None, :])

        extreme_counts += np.sum(
            np.abs(permutation_combined_rho) >= observed_absolute[None, :], axis=0
        )

        completed += current_batch

    permutation_pvalues[keep_positions] = (extreme_counts + 1) / (n_permutations + 1)

    return permutation_pvalues


def CalculateGeneProfileCorrelations(
    pdata: AnnData,
    target_gene: str,
    *,
    sample_col: str = "sample",
    stage_col: str = "celltype",
    condition_col: str = "condition",
    counts_layer: str = "counts",
    cell_count_col: str = "psbulk_cells",
    stage_order: Sequence[str] | None = None,
    min_cells: int = 20,
    min_cpm: float = 1,
    min_detected_stages: int = 3,
    min_stages: int = 4,
    min_samples: int = 2,
    method: str = "pearson",
    n_permutations: int = 2000,
    permutation_batch_size: int = 100,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Correlate one target gene against all detected genes.

    Correlations are calculated independently in each biological sample
    across maturation stages.

    Sample correlations are combined within each condition using Fisher's z
    transformation.

    The returned p-values are:

    pvalue
        Approximate two-sided p-value based on the combined Fisher z.

    padj
        Benjamini-Hochberg adjusted p-value within each condition.

    permutation_pvalue
        Empirical two-sided p-value obtained by independently permuting the
        target-gene stage order in each biological sample.
    """

    if method not in {"pearson", "spearman"}:
        raise ValueError("`method` must be 'pearson' or 'spearman'.")

    if n_permutations < 0:
        raise ValueError("`n_permutations` cannot be negative.")

    if target_gene not in pdata.var_names:
        raise KeyError(f"{target_gene!r} was not found.")

    if counts_layer not in pdata.layers:
        raise KeyError(f"Layer {counts_layer!r} was not found.")

    required_columns = [sample_col, stage_col, condition_col, cell_count_col]
    missing_columns = [column for column in required_columns if column not in pdata.obs.columns]

    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    # Copy metadata.
    metadata = pdata.obs[required_columns].copy()
    metadata["_row"] = np.arange(pdata.n_obs)

    # Keep selected stages.
    if stage_order is not None:
        stage_order = list(stage_order)

        metadata = metadata.loc[metadata[stage_col].isin(stage_order)].copy()
        metadata[stage_col] = pd.Categorical(metadata[stage_col], categories=stage_order, ordered=True)

    # Check duplicated pseudobulks.
    duplicated = metadata.duplicated([sample_col, condition_col, stage_col], keep=False)

    if duplicated.any():
        raise ValueError(
            "More than one pseudobulk was found for the same sample, condition and maturation stage."
        )

    count_matrix = pdata.layers[counts_layer]

    # Calculate library size for every pseudobulk.
    library_sizes = np.asarray(count_matrix.sum(axis=1)).ravel().astype(float)
    row_positions = metadata["_row"].to_numpy(dtype=int)
    metadata["library_size"] = library_sizes[row_positions]

    # Keep valid pseudobulks.
    metadata = metadata.loc[
        metadata[cell_count_col].ge(min_cells) & metadata["library_size"].gt(0)
    ].copy()

    target_position = pdata.var_names.get_loc(target_gene)
    gene_names = np.asarray(pdata.var_names)
    rng = np.random.default_rng(random_state)

    sample_tables = []
    condition_tables = []

    # Analyze each condition independently.
    for condition, condition_data in metadata.groupby(condition_col, observed=True, sort=False):
        samples = []

        # Calculate one correlation profile per biological sample.
        for sample, sample_data in condition_data.groupby(sample_col, observed=True, sort=False):
            if stage_order is not None:
                sample_data = (
                    sample_data.set_index(stage_col).reindex(stage_order)
                    .dropna(subset=["_row"]).reset_index()
                )
            else:
                sample_data = sample_data.sort_values(stage_col)

            rows = sample_data["_row"].to_numpy(dtype=int)

            if len(rows) < min_stages:
                continue

            # Extract pseudobulk counts.
            sample_counts = _ToDense(count_matrix[rows]).astype(float)
            sample_library_sizes = library_sizes[rows]

            # Calculate CPM.
            sample_cpm = np.divide(
                sample_counts,
                sample_library_sizes[:, None],
                out=np.zeros_like(sample_counts, dtype=float),
                where=(sample_library_sizes[:, None] > 0),
            ) * 1_000_000

            # Calculate log2(CPM + 1).
            sample_expression = np.log2(sample_cpm + 1)

            # Check target-gene detection.
            target_detected_stages = (sample_cpm[:, target_position] >= min_cpm).sum()

            if target_detected_stages < min_detected_stages:
                continue

            # Convert values into ranks for Spearman.
            if method == "spearman":
                correlation_expression = (
                    pd.DataFrame(sample_expression).rank(axis=0, method="average").to_numpy()
                )
            else:
                correlation_expression = sample_expression

            # Center and unit-normalize every gene's profile.
            target_unit, gene_units, gene_norms = _CenteredUnitProfiles(
                correlation_expression, target_position
            )

            if target_unit is None:
                continue

            # Correlate target against every gene.
            correlations = target_unit @ gene_units

            # Require gene detection in enough stages.
            detected_genes = (sample_cpm >= min_cpm).sum(axis=0) >= min_detected_stages
            valid_genes = detected_genes & (gene_norms > 0) & np.isfinite(correlations)

            # Exclude the target itself.
            valid_genes[target_position] = False
            valid_positions = np.flatnonzero(valid_genes)

            sample_table = pd.DataFrame({
                "condition": condition,
                "sample": sample,
                "gene": gene_names[valid_positions],
                "rho": correlations[valid_positions],
                "n_stages": len(rows),
            })

            sample_tables.append(sample_table)

            samples.append({
                "sample": sample,
                "rho": correlations,
                "valid": valid_genes,
                "n_stages": len(rows),
                "weight": len(rows) - 3,
                "target_unit": target_unit,
                "gene_units": gene_units,
            })

        if len(samples) < min_samples:
            warnings.warn(
                f"Condition {condition!r} did not have enough valid samples for "
                f"{target_gene!r} correlations."
            )
            continue

        # Collect sample-level correlations.
        rho_matrix = np.vstack([sample["rho"] for sample in samples])
        valid_matrix = np.vstack([sample["valid"] for sample in samples])
        weights = np.asarray([sample["weight"] for sample in samples], dtype=float)

        valid_sample_count = valid_matrix.sum(axis=0)
        keep_genes = valid_sample_count >= min_samples
        keep_positions = np.flatnonzero(keep_genes)

        if len(keep_positions) == 0:
            continue

        # Fisher-z transformation.
        combined_rho, _, weight_sum, pvalues = _CombineFisherZ(
            rho_matrix, valid_matrix, weights, pdata.n_vars
        )

        # Calculate empirical permutation p-values.
        permutation_pvalues = _PermutationPValues(
            samples, keep_positions, combined_rho, weight_sum,
            n_permutations, permutation_batch_size, rng, pdata.n_vars,
            unit_key="n_stages",
        )

        # Sample-level descriptive statistics.
        rho_valid = np.where(valid_matrix, rho_matrix, np.nan)

        mean_rho = np.nanmean(rho_valid, axis=0)
        min_rho = np.nanmin(rho_valid, axis=0)
        max_rho = np.nanmax(rho_valid, axis=0)
        min_abs_rho = np.nanmin(np.abs(rho_valid), axis=0)

        all_positive = np.all(np.where(valid_matrix, rho_matrix > 0, True), axis=0)
        all_negative = np.all(np.where(valid_matrix, rho_matrix < 0, True), axis=0)
        direction_consistent = all_positive | all_negative

        condition_table = pd.DataFrame({
            "condition": condition,
            "gene": gene_names[keep_positions],
            "n_samples": valid_sample_count[keep_positions],
            "combined_rho": combined_rho[keep_positions],
            "mean_rho": mean_rho[keep_positions],
            "min_rho": min_rho[keep_positions],
            "max_rho": max_rho[keep_positions],
            "min_abs_rho": min_abs_rho[keep_positions],
            "direction_consistent": direction_consistent[keep_positions],
            "pvalue": pvalues[keep_positions],
            "permutation_pvalue": permutation_pvalues[keep_positions],
        })

        condition_tables.append(condition_table)

    if not sample_tables:
        raise ValueError("No valid sample-level correlations were calculated.")

    if not condition_tables:
        raise ValueError("No condition had enough valid correlations.")

    sample_correlations = pd.concat(sample_tables, ignore_index=True)
    correlation_table = pd.concat(condition_tables, ignore_index=True)

    # Adjust p-values independently in each condition.
    correlation_table["padj"] = (
        correlation_table.groupby("condition", observed=True)["pvalue"].transform(_AdjustPValuesBH)
    )

    correlation_table["abs_rho"] = correlation_table["combined_rho"].abs()
    correlation_table["direction"] = np.where(correlation_table["combined_rho"] >= 0, "positive", "negative")

    # Rank consistent and stronger correlations first.
    correlation_table = correlation_table.sort_values(
        ["condition", "direction_consistent", "abs_rho"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    return sample_correlations, correlation_table


def CalculateGeneCellCorrelations(
    adata: AnnData,
    target_gene: str,
    *,
    sample_col: str = "sample",
    condition_col: str = "condition",
    stage_col: str | None = "celltype",
    stages: Sequence[str] | None = None,
    counts_layer: str = "counts",
    min_cells: int = 200,
    min_cpm: float = 1,
    min_detected_cells: int = 20,
    min_samples: int = 2,
    method: str = "pearson",
    n_permutations: int = 0,
    permutation_batch_size: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Correlate one target gene against all detected genes, using individual
    cells (not stage-level pseudobulk) as the unit of observation.

    Correlations are calculated independently in each biological sample,
    mixing all of that sample's cells together regardless of maturation
    stage. This is a complement to `CalculateGeneProfileCorrelations`, not a
    replacement for it: a check for whether a stage-profile correlation also
    holds when cell-to-cell variation is not first collapsed into per-stage
    pseudobulk averages. `stage_col`/`stages` only optionally restrict which
    cells are included (e.g. dropping an unannotated group) -- unlike the
    pseudobulk version, stage is not an axis here, so there is no
    `stage_order` to reindex.

    Sample correlations are combined within each condition using Fisher's z
    transformation, exactly as in `CalculateGeneProfileCorrelations`.

    Genes are pre-filtered once (by detection across all included cells,
    pooled) before anything is densified, so the per-sample expression
    matrices only ever cover the reduced candidate gene set, not all of
    `adata.var_names` -- individual cells vastly outnumber pseudobulk
    stages, so densifying every gene up front would be wasteful.

    `n_permutations` defaults to 0 (skipped): with thousands of cells per
    sample, the analytic Fisher-z p-value is already well behaved, and a
    permutation test that reshuffles cell order for every kept gene scales
    with `n_cells x n_genes_kept x n_permutations`, which gets expensive
    fast at this resolution. Pass `n_permutations > 0` only if you
    specifically want it.

    See `CalculateGeneProfileCorrelations` for what `pvalue`/`padj`/
    `permutation_pvalue` mean -- identical here.
    """

    if method not in {"pearson", "spearman"}:
        raise ValueError("`method` must be 'pearson' or 'spearman'.")

    if n_permutations < 0:
        raise ValueError("`n_permutations` cannot be negative.")

    if stages is not None and stage_col is None:
        raise ValueError("`stage_col` must be set to use `stages`.")

    if target_gene not in adata.var_names:
        raise KeyError(f"{target_gene!r} was not found.")

    if counts_layer not in adata.layers:
        raise KeyError(f"Layer {counts_layer!r} was not found.")

    required_columns = [sample_col, condition_col]

    if stage_col is not None:
        required_columns.append(stage_col)

    missing_columns = [column for column in required_columns if column not in adata.obs.columns]

    if missing_columns:
        raise KeyError(f"Columns not found: {missing_columns}")

    # Copy metadata.
    metadata = adata.obs[required_columns].copy()
    metadata["_row"] = np.arange(adata.n_obs)

    # Optionally restrict to a subset of stages/celltypes (not an axis here).
    if stages is not None:
        metadata = metadata.loc[metadata[stage_col].isin(list(stages))].copy()

    count_matrix = adata.layers[counts_layer]
    target_position = adata.var_names.get_loc(target_gene)
    gene_names = np.asarray(adata.var_names)
    n_genes = adata.n_vars
    rng = np.random.default_rng(random_state)

    # Pre-filter genes once, pooling every included cell, so the per-sample
    # loop below only ever densifies this reduced candidate set. Only the
    # sparse matrix's nonzero entries are touched (no dense n_cells x n_genes
    # matrix is built here).
    prefilter_rows = metadata["_row"].to_numpy(dtype=int)
    prefilter_counts = count_matrix[prefilter_rows]

    if not sparse.issparse(prefilter_counts):
        prefilter_counts = sparse.csr_matrix(prefilter_counts)

    prefilter_library_sizes = np.asarray(prefilter_counts.sum(axis=1)).ravel().astype(float)
    prefilter_valid_cells = prefilter_library_sizes > 0

    prefilter_counts = prefilter_counts[prefilter_valid_cells]
    prefilter_library_sizes = prefilter_library_sizes[prefilter_valid_cells]

    prefilter_threshold = min_cpm * prefilter_library_sizes / 1_000_000
    prefilter_coo = prefilter_counts.tocoo()
    prefilter_detected = prefilter_coo.data >= prefilter_threshold[prefilter_coo.row]
    detected_counts = np.bincount(prefilter_coo.col[prefilter_detected], minlength=n_genes)

    candidate_columns = np.flatnonzero(detected_counts >= min_detected_cells)

    if target_position not in candidate_columns:
        candidate_columns = np.sort(np.append(candidate_columns, target_position))

    target_local_position = int(np.searchsorted(candidate_columns, target_position))
    gene_names_kept = gene_names[candidate_columns]
    n_candidate_genes = len(candidate_columns)

    sample_tables = []
    condition_tables = []

    # Analyze each condition independently.
    for condition, condition_data in metadata.groupby(condition_col, observed=True, sort=False):
        samples = []

        # Calculate one correlation profile per biological sample.
        for sample, sample_data in condition_data.groupby(sample_col, observed=True, sort=False):
            rows = sample_data["_row"].to_numpy(dtype=int)

            sample_counts_full = count_matrix[rows]

            if not sparse.issparse(sample_counts_full):
                sample_counts_full = sparse.csr_matrix(sample_counts_full)

            # Library size uses every gene, not just the candidate subset,
            # so CPM stays a true per-cell rate.
            library_sizes = np.asarray(sample_counts_full.sum(axis=1)).ravel().astype(float)
            valid_cells = library_sizes > 0

            if valid_cells.sum() < min_cells:
                continue

            library_sizes = library_sizes[valid_cells]
            sample_counts = _ToDense(
                sample_counts_full[valid_cells][:, candidate_columns]
            ).astype(float)

            # Calculate CPM.
            sample_cpm = np.divide(
                sample_counts,
                library_sizes[:, None],
                out=np.zeros_like(sample_counts, dtype=float),
                where=(library_sizes[:, None] > 0),
            ) * 1_000_000

            # Calculate log2(CPM + 1).
            sample_expression = np.log2(sample_cpm + 1)

            # Check target-gene detection within this sample.
            target_detected_cells = (sample_cpm[:, target_local_position] >= min_cpm).sum()

            if target_detected_cells < min_detected_cells:
                continue

            # Convert values into ranks for Spearman.
            if method == "spearman":
                correlation_expression = (
                    pd.DataFrame(sample_expression).rank(axis=0, method="average").to_numpy()
                )
            else:
                correlation_expression = sample_expression

            # Center and unit-normalize every gene's profile.
            target_unit, gene_units, gene_norms = _CenteredUnitProfiles(
                correlation_expression, target_local_position
            )

            if target_unit is None:
                continue

            # Correlate target against every gene.
            correlations = target_unit @ gene_units

            # Require gene detection in enough cells.
            detected_genes = (sample_cpm >= min_cpm).sum(axis=0) >= min_detected_cells
            valid_genes = detected_genes & (gene_norms > 0) & np.isfinite(correlations)

            # Exclude the target itself.
            valid_genes[target_local_position] = False
            valid_positions = np.flatnonzero(valid_genes)

            n_sample_cells = int(valid_cells.sum())

            sample_table = pd.DataFrame({
                "condition": condition,
                "sample": sample,
                "gene": gene_names_kept[valid_positions],
                "rho": correlations[valid_positions],
                "n_cells": n_sample_cells,
            })

            sample_tables.append(sample_table)

            samples.append({
                "sample": sample,
                "rho": correlations,
                "valid": valid_genes,
                "n_cells": n_sample_cells,
                "weight": n_sample_cells - 3,
                "target_unit": target_unit,
                "gene_units": gene_units,
            })

        if len(samples) < min_samples:
            warnings.warn(
                f"Condition {condition!r} did not have enough valid samples for "
                f"{target_gene!r} cell-level correlations."
            )
            continue

        # Collect sample-level correlations.
        rho_matrix = np.vstack([sample["rho"] for sample in samples])
        valid_matrix = np.vstack([sample["valid"] for sample in samples])
        weights = np.asarray([sample["weight"] for sample in samples], dtype=float)

        valid_sample_count = valid_matrix.sum(axis=0)
        keep_genes = valid_sample_count >= min_samples
        keep_positions = np.flatnonzero(keep_genes)

        if len(keep_positions) == 0:
            continue

        # Fisher-z transformation.
        combined_rho, _, weight_sum, pvalues = _CombineFisherZ(
            rho_matrix, valid_matrix, weights, n_candidate_genes
        )

        # Calculate empirical permutation p-values.
        permutation_pvalues = _PermutationPValues(
            samples, keep_positions, combined_rho, weight_sum,
            n_permutations, permutation_batch_size, rng, n_candidate_genes,
            unit_key="n_cells",
        )

        # Sample-level descriptive statistics.
        rho_valid = np.where(valid_matrix, rho_matrix, np.nan)

        mean_rho = np.nanmean(rho_valid, axis=0)
        min_rho = np.nanmin(rho_valid, axis=0)
        max_rho = np.nanmax(rho_valid, axis=0)
        min_abs_rho = np.nanmin(np.abs(rho_valid), axis=0)

        all_positive = np.all(np.where(valid_matrix, rho_matrix > 0, True), axis=0)
        all_negative = np.all(np.where(valid_matrix, rho_matrix < 0, True), axis=0)
        direction_consistent = all_positive | all_negative

        condition_table = pd.DataFrame({
            "condition": condition,
            "gene": gene_names_kept[keep_positions],
            "n_samples": valid_sample_count[keep_positions],
            "combined_rho": combined_rho[keep_positions],
            "mean_rho": mean_rho[keep_positions],
            "min_rho": min_rho[keep_positions],
            "max_rho": max_rho[keep_positions],
            "min_abs_rho": min_abs_rho[keep_positions],
            "direction_consistent": direction_consistent[keep_positions],
            "pvalue": pvalues[keep_positions],
            "permutation_pvalue": permutation_pvalues[keep_positions],
        })

        condition_tables.append(condition_table)

    if not sample_tables:
        raise ValueError("No valid sample-level correlations were calculated.")

    if not condition_tables:
        raise ValueError("No condition had enough valid correlations.")

    sample_correlations = pd.concat(sample_tables, ignore_index=True)
    correlation_table = pd.concat(condition_tables, ignore_index=True)

    # Adjust p-values independently in each condition.
    correlation_table["padj"] = (
        correlation_table.groupby("condition", observed=True)["pvalue"].transform(_AdjustPValuesBH)
    )

    correlation_table["abs_rho"] = correlation_table["combined_rho"].abs()
    correlation_table["direction"] = np.where(correlation_table["combined_rho"] >= 0, "positive", "negative")

    # Rank consistent and stronger correlations first.
    correlation_table = correlation_table.sort_values(
        ["condition", "direction_consistent", "abs_rho"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    return sample_correlations, correlation_table


def SelectTopCorrelatedGenes(
    correlation_table: pd.DataFrame,
    condition: str,
    *,
    n_genes: int = 5,
    require_consistent: bool = True,
    max_padj: float | None = None,
) -> pd.DataFrame:
    """
    Select genes with the strongest absolute correlations.

    Positive and negative correlations are both included.
    """

    result = correlation_table.loc[correlation_table["condition"].eq(condition)].copy()

    if require_consistent:
        result = result.loc[result["direction_consistent"]]

    if max_padj is not None:
        result = result.loc[result["padj"] <= max_padj]

    return result.sort_values("abs_rho", ascending=False).head(n_genes).reset_index(drop=True)