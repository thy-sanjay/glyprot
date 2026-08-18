"""
Generalized downstream analysis pipeline for FragPipe/O-Pair Search
glycoproteomics PSM output: QC, glycan composition classification,
quantification, sample-level QC (normalization check, correlation, PCA, CV),
differential abundance testing, GO (BP/MF/CC) + pathway enrichment, and
STRING PPI network analysis.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_DIR = Path(r"D:\Projects\GlyProt")
PSM_FILE = BASE_DIR / "psm.csv"
STRING_FILE = BASE_DIR / "string_filtered.csv"

RESOURCES_DIR = BASE_DIR / "resources"
GO_BP_GMT = RESOURCES_DIR / "GO_Biological_Process_2023.gmt"
GO_MF_GMT = RESOURCES_DIR / "GO_Molecular_Function_2023.gmt"
GO_CC_GMT = RESOURCES_DIR / "GO_Cellular_Component_2023.gmt"
REACTOME_GMT = RESOURCES_DIR / "Reactome_2022.gmt"
# Download (once, offline afterwards) from:
#   https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023
#   https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Molecular_Function_2023
#   https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Cellular_Component_2023
#   https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022
# Save each downloaded file with a .gmt extension into RESOURCES_DIR.

OUTPUT_DIR = BASE_DIR / "results"
FIG_DIR = OUTPUT_DIR / "figures"

# Sample/channel columns for the two conditions being compared change it according to your data
GROUP_A_LABEL = "Tuni"
GROUP_A_CHANNELS = ["Intensity Tuni_1", "Intensity Tuni_2", "Intensity Tuni_3"]
GROUP_B_LABEL = "Ctrl"
GROUP_B_CHANNELS = ["Intensity Ctrl_4", "Intensity Ctrl_5", "Intensity Ctrl_6"]
ALL_CHANNELS = GROUP_A_CHANNELS + GROUP_B_CHANNELS

# Column names in the PSM file
GENE_COLUMN = "Gene"
MODIFIED_PEPTIDE_COLUMN = "Modified Peptide"
GLYCAN_COMPOSITION_COLUMN = "Total Glycan Composition"
NUMBER_OF_GLYCANS_COLUMN = "Number of Glycans"
CONFIDENCE_COLUMN = "Confidence Level"
ASSIGNED_MODS_COLUMN = "Assigned Modifications"
DECOY_COLUMN = "Is Decoy"
CONTAMINANT_COLUMN = "Is Contaminant"

SITE_CONFIDENCE_LEVELS = ["Level1", "Level1b"]
EXCLUDE_CYSTEINE_GLYCANS = True

LOG2FC_THRESH = 0.5
PADJ_THRESH = 0.05

STRING_COL_OVERRIDE = {
    # "protein1": "node1", "protein2": "node2", "score": "combined_score"
}

RANDOM_SEED = 0
TOP_N_HEATMAP = 20
TOP_N_NETWORK_LABELS = 15

# ==============================================================================

np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid", font_scale=0.95)


def log(msg):
    print(f"[pipeline] {msg}")


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def savefig(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"saved figure -> {path.name}")


def channel_labels():
    labels = {}
    for c in GROUP_A_CHANNELS:
        labels[c] = f"{GROUP_A_LABEL}_{GROUP_A_CHANNELS.index(c) + 1}"
    for c in GROUP_B_CHANNELS:
        labels[c] = f"{GROUP_B_LABEL}_{GROUP_B_CHANNELS.index(c) + 1}"
    return labels


def channel_group_map():
    m = {}
    for c in GROUP_A_CHANNELS:
        m[c] = GROUP_A_LABEL
    for c in GROUP_B_CHANNELS:
        m[c] = GROUP_B_LABEL
    return m


# ==============================================================================
# 1. LOAD & QC
# ==============================================================================

def load_psm():
    log(f"loading PSM file: {PSM_FILE}")
    df = pd.read_csv(PSM_FILE, sep=None, engine="python")
    log(f"raw PSMs: {len(df):,}  |  columns: {df.shape[1]}")

    required = ALL_CHANNELS + [GENE_COLUMN, GLYCAN_COMPOSITION_COLUMN,
                                NUMBER_OF_GLYCANS_COLUMN, CONFIDENCE_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"psm file is missing expected columns: {missing}. "
                          f"Check column names against the CONFIGURATION section.")

    if DECOY_COLUMN in df.columns:
        n = df[DECOY_COLUMN].astype(bool).sum()
        df = df[~df[DECOY_COLUMN].astype(bool)]
        log(f"removed {n} decoy PSMs")
    if CONTAMINANT_COLUMN in df.columns:
        n = df[CONTAMINANT_COLUMN].astype(bool).sum()
        df = df[~df[CONTAMINANT_COLUMN].astype(bool)]
        log(f"removed {n} contaminant PSMs")

    log(f"PSMs after decoy/contaminant filtering: {len(df):,}")
    return df


def plot_qc(df):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    conf = df[CONFIDENCE_COLUMN].fillna("Unassigned").value_counts()
    axes[0, 0].bar(conf.index.astype(str), conf.values, color="#4C72B0")
    axes[0, 0].set_title("PSM Confidence Level")
    axes[0, 0].set_ylabel("PSM count")
    axes[0, 0].tick_params(axis="x", rotation=30)

    if "Charge" in df.columns:
        charge = df["Charge"].value_counts().sort_index()
        axes[0, 1].bar(charge.index.astype(str), charge.values, color="#55A868")
        axes[0, 1].set_title("Precursor Charge State")
        axes[0, 1].set_ylabel("PSM count")

    if "Number of Missed Cleavages" in df.columns:
        mc = df["Number of Missed Cleavages"].value_counts().sort_index()
        axes[1, 0].bar(mc.index.astype(str), mc.values, color="#C44E52")
        axes[1, 0].set_title("Missed Cleavages")
        axes[1, 0].set_ylabel("PSM count")

    if "Hyperscore" in df.columns:
        axes[1, 1].hist(df["Hyperscore"].dropna(), bins=40, color="#8172B2")
        axes[1, 1].set_title("Hyperscore Distribution")
        axes[1, 1].set_xlabel("Hyperscore")

    fig.suptitle("PSM-Level QC Summary", fontsize=14, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "01_qc_summary")


# ==============================================================================
# 2. GLYCAN COMPOSITION CLASSIFICATION
# ==============================================================================

MONOSACCHARIDE_TOKENS = {"Hex", "HexNAc", "HexNAt", "Fuc", "NeuAc", "NeuGc",
                          "Pent", "Xyl", "Man", "GlcNAc", "GalNAc", "dHex"}
TOKEN_PATTERN = re.compile(r"([A-Za-z]+)\((\d+)\)")


def parse_composition(comp):
    counts = {}
    if pd.isna(comp):
        return counts
    for name, n in TOKEN_PATTERN.findall(str(comp)):
        counts[name] = counts.get(name, 0) + int(n)
    return counts


def classify_glycan(comp):
    counts = parse_composition(comp)
    mono = {k: v for k, v in counts.items() if k in MONOSACCHARIDE_TOKENS}
    if not mono:
        return "unclassified"

    hexnac = mono.get("HexNAc", 0) + mono.get("HexNAt", 0)
    hex_ = mono.get("Hex", 0)
    fuc = mono.get("Fuc", 0) + mono.get("dHex", 0)
    sia = mono.get("NeuAc", 0) + mono.get("NeuGc", 0)

    if hexnac == 2 and hex_ >= 5 and fuc == 0 and sia == 0:
        return "high_mannose"
    if hexnac == 2 and hex_ <= 3 and fuc == 0 and sia == 0:
        return "paucimannose"
    if sia > 0:
        return "sialylated"
    if fuc > 0:
        return "fucosylated"
    if hexnac >= 3:
        return "complex_hybrid"
    return "other"


def add_glycan_class(df):
    df = df.copy()
    df["glycan_class"] = df[GLYCAN_COMPOSITION_COLUMN].apply(classify_glycan)
    log("glycan class breakdown (all PSMs):")
    log(df["glycan_class"].value_counts(dropna=False).to_string())
    return df


def plot_glycan_class_composition(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df["glycan_class"].value_counts()
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
           colors=sns.color_palette("Set2", len(counts)))
    ax.set_title("PSM Composition by Glycan Class")
    fig.tight_layout()
    savefig(fig, "02_glycan_class_pie")


# ==============================================================================
# 3. FILTERING
# ==============================================================================

def has_cys_glycan(row):
    mods = row.get(ASSIGNED_MODS_COLUMN, np.nan)
    if pd.isna(mods):
        return False
    for token in str(mods).split(","):
        if re.match(r"^\s*\d*C\(", token) and "%" in str(mods):
            return True
    return False


def filter_for_quantification(df):
    q = df[
        (df[NUMBER_OF_GLYCANS_COLUMN] == 1)
        & df[GLYCAN_COMPOSITION_COLUMN].notna()
        & (df[ALL_CHANNELS].sum(axis=1) > 0)
    ].copy()
    log(f"PSMs retained for quantification (singly glycosylated, quantifiable): {len(q):,}")
    return q


def filter_for_site_analysis(df):
    s = df[df[CONFIDENCE_COLUMN].isin(SITE_CONFIDENCE_LEVELS)].copy()
    if EXCLUDE_CYSTEINE_GLYCANS and ASSIGNED_MODS_COLUMN in s.columns:
        cys_mask = s.apply(has_cys_glycan, axis=1)
        log(f"site-tier PSMs before Cys exclusion: {len(s):,}, flagged Cys-glycan: {cys_mask.sum()}")
        s = s[~cys_mask]
    log(f"site-tier PSMs after filtering: {len(s):,}")
    return s


# ==============================================================================
# 4. AGGREGATION & NORMALIZATION
# ==============================================================================

def plot_intensity_boxplot(df, log2cols, title, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = channel_labels()
    plot_data = df[log2cols].copy()
    plot_data.columns = [labels[c] for c in ALL_CHANNELS]
    plot_data = plot_data.melt(var_name="Channel", value_name="log2 intensity").dropna()
    group_colors = {labels[c]: ("#4C72B0" if channel_group_map()[c] == GROUP_A_LABEL else "#DD8452")
                    for c in ALL_CHANNELS}
    sns.boxplot(data=plot_data, x="Channel", y="log2 intensity",
                palette=group_colors, ax=ax)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    savefig(fig, fname)


def aggregate_and_normalize(quant_df):
    df = quant_df.copy()
    for c in ALL_CHANNELS:
        df[c] = df[c].replace(0, np.nan)
        df[f"log2_{c}"] = np.log2(df[c])

    log2cols = [f"log2_{c}" for c in ALL_CHANNELS]

    plot_intensity_boxplot(df, log2cols, "PSM Intensity Distribution - Before Normalization",
                            "03a_intensity_before_normalization")

    channel_medians = df[log2cols].median()
    grand_median = channel_medians.mean()
    for c in log2cols:
        df[c] = df[c] - channel_medians[c] + grand_median
    log("applied median-centering normalization across channels")

    plot_intensity_boxplot(df, log2cols, "PSM Intensity Distribution - After Normalization",
                            "03b_intensity_after_normalization")

    pep = df.groupby([GENE_COLUMN, MODIFIED_PEPTIDE_COLUMN, "glycan_class"])[log2cols].median().reset_index()
    log(f"aggregated to {len(pep):,} unique glycopeptides")

    prot = pep.groupby(GENE_COLUMN)[log2cols].median()
    prot = prot.dropna(thresh=max(2, len(log2cols) // 2))
    log(f"aggregated to {len(prot):,} quantifiable proteins")

    return pep, prot, log2cols


# ==============================================================================
# 5. SAMPLE-LEVEL QC: CORRELATION, PCA, REPLICATE CV
# ==============================================================================

def plot_sample_correlation(prot_df, log2cols):
    labels = channel_labels()
    mat = prot_df[log2cols].dropna()
    if mat.shape[0] < 3:
        log("too few complete-case proteins for correlation heatmap, skipping")
        return
    mat.columns = [labels[c] for c in ALL_CHANNELS]
    corr = mat.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="viridis", vmin=corr.values.min(),
                vmax=1.0, ax=ax, cbar_kws={"label": "Pearson r"})
    ax.set_title("Sample-to-Sample Correlation (Protein-Level log2 Intensities)")
    fig.tight_layout()
    savefig(fig, "04_sample_correlation_heatmap")


def plot_pca(prot_df, log2cols):
    labels = channel_labels()
    groups = channel_group_map()
    mat = prot_df[log2cols].dropna()
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        log("too few complete-case proteins/samples for PCA, skipping")
        return

    X = StandardScaler().fit_transform(mat.T.values)
    pca = PCA(n_components=min(2, X.shape[0] - 1))
    coords = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(ALL_CHANNELS):
        color = "#4C72B0" if groups[c] == GROUP_A_LABEL else "#DD8452"
        ax.scatter(coords[i, 0], coords[i, 1] if coords.shape[1] > 1 else 0,
                   s=140, color=color, edgecolor="black", zorder=3)
        ax.annotate(labels[c], (coords[i, 0], coords[i, 1] if coords.shape[1] > 1 else 0),
                    fontsize=9, xytext=(6, 6), textcoords="offset points")

    ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
    if coords.shape[1] > 1:
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
    else:
        ax.set_ylabel("PC2 (not available, too few samples)")
    ax.set_title("PCA of Protein-Level Intensities\n(based on complete-case proteins across all channels)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4C72B0",
                          markersize=10, label=GROUP_A_LABEL),
               plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#DD8452",
                          markersize=10, label=GROUP_B_LABEL)]
    ax.legend(handles=handles)
    fig.tight_layout()
    savefig(fig, "05_pca")

    log(f"PCA on {mat.shape[0]} complete-case proteins, "
        f"PC1={var_exp[0]:.1f}% variance" +
        (f", PC2={var_exp[1]:.1f}% variance" if len(var_exp) > 1 else ""))


def plot_replicate_cv(prot_df, log2cols):
    records = []
    for channels, label in [(GROUP_A_CHANNELS, GROUP_A_LABEL), (GROUP_B_CHANNELS, GROUP_B_LABEL)]:
        cols = [f"log2_{c}" for c in channels]
        if len(cols) < 2:
            continue
        lin = 2 ** prot_df[cols]
        mean = lin.mean(axis=1)
        std = lin.std(axis=1)
        cv = (std / mean * 100).dropna()
        for v in cv:
            records.append({"Group": label, "CV (%)": v})

    if not records:
        log("not enough replicates per group to compute CV, skipping")
        return

    cv_df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(data=cv_df, x="Group", y="CV (%)",
                palette=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title("Protein Quantification Replicate CV")
    fig.tight_layout()
    savefig(fig, "06_replicate_cv")

    log("median replicate CV% by group:")
    log(cv_df.groupby("Group")["CV (%)"].median().to_string())


# ==============================================================================
# 6. DIFFERENTIAL ABUNDANCE
# ==============================================================================

def differential_test(prot_df, log2cols):
    a_cols = [f"log2_{c}" for c in GROUP_A_CHANNELS]
    b_cols = [f"log2_{c}" for c in GROUP_B_CHANNELS]

    def _test(row):
        a = row[a_cols].dropna().values
        b = row[b_cols].dropna().values
        if len(a) < 2 or len(b) < 2:
            return pd.Series({"log2FC": np.nan, "pval": np.nan})
        stat, p = stats.ttest_ind(a, b, equal_var=False)
        return pd.Series({"log2FC": np.mean(a) - np.mean(b), "pval": p})

    res = prot_df.apply(_test, axis=1).dropna()

    res = res.sort_values("pval").copy()
    n = len(res)
    ranks = np.arange(1, n + 1)
    res["padj"] = res["pval"].values * n / ranks
    res["padj"] = res["padj"][::-1].cummin()[::-1]
    res["padj"] = res["padj"].clip(upper=1.0)

    res["regulation"] = "not significant"
    res.loc[(res["log2FC"] > LOG2FC_THRESH) & (res["padj"] < PADJ_THRESH), "regulation"] = "up"
    res.loc[(res["log2FC"] < -LOG2FC_THRESH) & (res["padj"] < PADJ_THRESH), "regulation"] = "down"

    n_up = (res["regulation"] == "up").sum()
    n_down = (res["regulation"] == "down").sum()
    log(f"differential proteins ({GROUP_A_LABEL} vs {GROUP_B_LABEL}): {n_up} up, {n_down} down")

    return res


def plot_volcano(res):
    fig, ax = plt.subplots(figsize=(7, 6))
    res = res.copy()
    res["neglog10padj"] = -np.log10(res["padj"].replace(0, 1e-300))

    colors = {"up": "#C44E52", "down": "#4C72B0", "not significant": "lightgrey"}
    for reg, sub in res.groupby("regulation"):
        ax.scatter(sub["log2FC"], sub["neglog10padj"], s=18, alpha=0.7,
                   c=colors[reg], label=reg)

    ax.axvline(LOG2FC_THRESH, ls="--", c="grey", lw=0.8)
    ax.axvline(-LOG2FC_THRESH, ls="--", c="grey", lw=0.8)
    ax.axhline(-np.log10(PADJ_THRESH), ls="--", c="grey", lw=0.8)

    top_hits = pd.concat([
        res[res["regulation"] == "up"].sort_values("padj").head(8),
        res[res["regulation"] == "down"].sort_values("padj").head(8),
    ])
    for gene, row in top_hits.iterrows():
        ax.annotate(gene, (row["log2FC"], row["neglog10padj"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel(f"log2({GROUP_A_LABEL} / {GROUP_B_LABEL})")
    ax.set_ylabel("-log10(adj. P value)")
    ax.set_title("Differential Protein Glycosylation")
    ax.legend()
    fig.tight_layout()
    savefig(fig, "07_volcano")


def plot_heatmap(prot_df, res, log2cols):
    sig = res[res["regulation"] != "not significant"].copy()
    sig["abs_fc"] = sig["log2FC"].abs()
    top = sig.sort_values("abs_fc", ascending=False).head(TOP_N_HEATMAP).index

    if len(top) == 0:
        log("no significant proteins to plot in heatmap, skipping")
        return

    labels = channel_labels()
    mat = prot_df.loc[top, log2cols]
    mat.columns = [labels[c] for c in ALL_CHANNELS]
    z = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(7, max(5, 0.3 * len(top))))
    sns.heatmap(z, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "row z-score"})
    ax.set_title(f"Top {len(top)} Significant Glycoproteins")
    fig.tight_layout()
    savefig(fig, "08_top_hits_heatmap")


def plot_glycan_class_boxplot(pep, res):
    dom_class = pep.groupby(GENE_COLUMN)["glycan_class"].agg(lambda x: x.value_counts().idxmax())
    merged = res.join(dom_class, how="left")
    classes = merged["glycan_class"].dropna().unique().tolist()

    if len(classes) < 2:
        log("fewer than 2 glycan classes present, skipping class-stratified boxplot")
        return merged

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=merged, x="glycan_class", y="log2FC", order=classes, ax=ax)
    sns.stripplot(data=merged, x="glycan_class", y="log2FC", order=classes,
                  color="black", alpha=0.4, size=3, ax=ax)
    ax.axhline(0, ls="--", c="grey", lw=0.8)
    ax.set_title("log2FC Distribution by Glycan Class")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    savefig(fig, "09_glycan_class_boxplot")

    log("median log2FC by glycan class:")
    log(merged.groupby("glycan_class")["log2FC"].median().to_string())
    return merged


# ==============================================================================
# 7. GO / PATHWAY ENRICHMENT (offline, local GMT files)
# ==============================================================================

def run_enrichment(res):
    libraries = [
        (GO_BP_GMT, "GO_BP"),
        (GO_MF_GMT, "GO_MF"),
        (GO_CC_GMT, "GO_CC"),
        (REACTOME_GMT, "Reactome"),
    ]
    available = [(p, l) for p, l in libraries if p.exists()]
    if not available:
        log("no GO/pathway GMT files found in resources/ -- skipping enrichment.")
        return None

    try:
        import gseapy as gp
    except ImportError:
        log("gseapy not installed (`pip install gseapy`) -- skipping enrichment.")
        return None

    background = list(res.index)
    up_genes = list(res[res["regulation"] == "up"].index)
    down_genes = list(res[res["regulation"] == "down"].index)

    all_results = []
    for gmt_path, label in available:
        for genelist, direction in [(up_genes, "up"), (down_genes, "down")]:
            if len(genelist) < 3:
                log(f"too few {direction}regulated genes for {label}, skipping.")
                continue
            try:
                enr = gp.enrich(gene_list=genelist, gene_sets=str(gmt_path),
                                 background=background, outdir=None)
                df = enr.results.copy()
                df["library"] = label
                df["direction"] = direction
                df = df.sort_values("Adjusted P-value").head(15)
                all_results.append(df)
                log(f"{label} ({direction}, n={len(genelist)}): "
                    f"{(df['Adjusted P-value'] < 0.05).sum()} terms at padj<0.05")
            except Exception as e:
                log(f"enrichment failed for {label}/{direction}: {e}")

    if not all_results:
        return None

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "enrichment_results.csv", index=False)
    plot_enrichment(combined)
    return combined


def plot_enrichment(enr_df):
    for (lib, direction), sub in enr_df.groupby(["library", "direction"]):
        sub = sub.sort_values("Adjusted P-value").head(10)
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(sub))))
        sub = sub.iloc[::-1]
        ax.barh(sub["Term"], -np.log10(sub["Adjusted P-value"]), color="#4C72B0")
        ax.set_xlabel("-log10(adj. P value)")
        ax.set_title(f"{lib} enrichment -- {direction}regulated proteins")
        fig.tight_layout()
        savefig(fig, f"10_enrichment_{lib}_{direction}")


# ==============================================================================
# 8. PROTEIN-PROTEIN INTERACTION NETWORK (STRING, offline)
# ==============================================================================

def detect_string_columns(df):
    if STRING_COL_OVERRIDE:
        return (STRING_COL_OVERRIDE.get("protein1"),
                STRING_COL_OVERRIDE.get("protein2"),
                STRING_COL_OVERRIDE.get("score"))

    p1_candidates = ["protein1", "Protein1", "node1", "Node1", "preferredName_A", "gene1"]
    p2_candidates = ["protein2", "Protein2", "node2", "Node2", "preferredName_B", "gene2"]
    score_candidates = ["combined_score", "combined score", "score", "Combined Score"]

    def _find(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None

    return _find(p1_candidates), _find(p2_candidates), _find(score_candidates)


def ppi_analysis(res):
    if not STRING_FILE.exists():
        log(f"STRING file not found at {STRING_FILE} -- skipping PPI analysis.")
        return None

    try:
        import networkx as nx
    except ImportError:
        log("networkx not installed (`pip install networkx`) -- skipping PPI analysis.")
        return None

    string_df = pd.read_csv(STRING_FILE, sep=None, engine="python")
    p1_col, p2_col, score_col = detect_string_columns(string_df)

    if p1_col is None or p2_col is None:
        log(f"could not auto-detect STRING protein columns in {list(string_df.columns)}. "
            f"Set STRING_COL_OVERRIDE and re-run. Skipping PPI.")
        return None

    log(f"using STRING columns: protein1='{p1_col}', protein2='{p2_col}', score='{score_col}'")

    G = nx.Graph()
    for _, row in string_df.iterrows():
        w = row[score_col] if score_col else 1.0
        G.add_edge(row[p1_col], row[p2_col], weight=w)
    log(f"STRING network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    sig_genes = set(res[res["regulation"] != "not significant"].index)
    sub_nodes = [n for n in G.nodes if n in sig_genes]
    subG = G.subgraph(sub_nodes).copy()
    log(f"subnetwork restricted to significant proteins: "
        f"{subG.number_of_nodes()} nodes, {subG.number_of_edges()} edges")

    if subG.number_of_nodes() == 0:
        log("no overlap between significant proteins and STRING network -- "
            "check gene naming consistency between the PSM file and STRING file.")
        return None

    degree = dict(subG.degree())
    hub_table = (pd.Series(degree, name="degree")
                 .sort_values(ascending=False)
                 .to_frame()
                 .join(res[["log2FC", "padj", "regulation"]], how="left"))
    hub_table.to_csv(OUTPUT_DIR / "ppi_hub_proteins.csv")
    log("top hub proteins in significant-protein subnetwork:")
    log(hub_table.head(10).to_string())

    plot_ppi_network(subG, res, degree)
    return hub_table


def plot_ppi_network(subG, res, degree):
    import networkx as nx
    fig, ax = plt.subplots(figsize=(10, 9))
    pos = nx.spring_layout(subG, seed=RANDOM_SEED, k=0.6)

    node_colors = []
    for n in subG.nodes:
        reg = res.loc[n, "regulation"] if n in res.index else "not significant"
        node_colors.append("#C44E52" if reg == "up" else "#4C72B0")

    node_sizes = [150 + 80 * degree.get(n, 0) for n in subG.nodes]

    nx.draw_networkx_edges(subG, pos, alpha=0.3, width=0.7, ax=ax)
    nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=node_sizes,
                            alpha=0.85, ax=ax)

    top_labels = dict(sorted(degree.items(), key=lambda x: -x[1])[:TOP_N_NETWORK_LABELS])
    nx.draw_networkx_labels(subG, pos, labels={n: n for n in top_labels}, font_size=8, ax=ax)

    ax.set_title("STRING PPI Network of Significant Glycoproteins\n"
                  "(red = up, blue = down; node size = degree)")
    ax.axis("off")
    fig.tight_layout()
    savefig(fig, "11_ppi_network")


# ==============================================================================
# 9. SUMMARY
# ==============================================================================

def write_summary(res, hub_table, enr_df):
    n_up = (res["regulation"] == "up").sum()
    n_down = (res["regulation"] == "down").sum()

    lines = []
    lines.append(f"Proteins quantified: {len(res)}")
    lines.append(f"Significant (|log2FC|>{LOG2FC_THRESH}, padj<{PADJ_THRESH}): "
                 f"{n_up} up, {n_down} down")

    if hub_table is not None and len(hub_table):
        lines.append("")
        lines.append("Top PPI hub proteins among significant glycoproteins:")
        for gene, row in hub_table.head(5).iterrows():
            lines.append(f"  {gene}: degree={int(row['degree'])}, "
                         f"log2FC={row['log2FC']:.2f}, regulation={row['regulation']}")

    if enr_df is not None and len(enr_df):
        lines.append("")
        lines.append("Top enriched terms:")
        for _, row in enr_df.sort_values("Adjusted P-value").head(10).iterrows():
            lines.append(f"  [{row['library']}/{row['direction']}] {row['Term']} "
                         f"(padj={row['Adjusted P-value']:.2e})")

    text = "\n".join(lines)
    print("\n" + text)
    with open(OUTPUT_DIR / "summary_report.txt", "w") as f:
        f.write(text)
    log(f"summary written -> {OUTPUT_DIR / 'summary_report.txt'}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    ensure_dirs()

    raw = load_psm()
    plot_qc(raw)

    typed = add_glycan_class(raw)
    plot_glycan_class_composition(typed)

    quant_psms = filter_for_quantification(typed)
    site_psms = filter_for_site_analysis(typed)
    site_psms.to_csv(OUTPUT_DIR / "site_level_filtered_psms.csv", index=False)

    pep, prot, log2cols = aggregate_and_normalize(quant_psms)
    prot.to_csv(OUTPUT_DIR / "protein_level_normalized_intensities.csv")

    plot_sample_correlation(prot, log2cols)
    plot_pca(prot, log2cols)
    plot_replicate_cv(prot, log2cols)

    res = differential_test(prot, log2cols)
    res.to_csv(OUTPUT_DIR / "differential_abundance_results.csv")

    plot_volcano(res)
    plot_heatmap(prot, res, log2cols)
    plot_glycan_class_boxplot(pep, res)

    enr_df = run_enrichment(res)
    hub_table = ppi_analysis(res)

    write_summary(res, hub_table, enr_df)

    log(f"\nDONE. All outputs in: {OUTPUT_DIR}")
    log(f"Figures in: {FIG_DIR}")


if __name__ == "__main__":
    main()
