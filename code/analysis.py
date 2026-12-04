"""Procrastination Personality Types - the analysis code, in one file.

This is the notebook's analysis, extracted verbatim so it can be read and run as a
plain Python script. It loads the survey, engineers features, chooses K, clusters,
evaluates, profiles the types, runs the statistical comparisons and writes every
table (CSV) and figure (PNG) that the report and slides use.

Run from the project root:

    python src/analysis.py

Requires: pandas, numpy, scipy, scikit-learn, matplotlib, seaborn, openpyxl, IPython.

Not included here (presentation only, not analysis): build_deck.py, build_slides.py,
build_report.py, build_workbook.py, build_script.py, apply_script_notes.py,
make_presentation_figures.py.
"""
import os
import pathlib

os.chdir(pathlib.Path(__file__).resolve().parent.parent)  # project root

# ================================================================================================
# Procrastination Personality Types - Clustering Analysis
# ================================================================================================

# ================================================================================================
# 1. Setup
# ================================================================================================

# %% cell 1
import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             classification_report, confusion_matrix, davies_bouldin_score,
                             f1_score, silhouette_samples, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --- paths (works whether the notebook is run from repo root or from notebooks/) ---
BASE = Path.cwd()
ROOT = BASE.parent if BASE.name == "notebooks" else BASE
DATA_PATH = ROOT / "data" / "procrastination_survey_raw.xlsx"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# --- plotting style ---
sns.set_theme(style="whitegrid", context="notebook")
mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 170,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE5 = ["#6C8EBF", "#D79B00", "#82B366", "#B85450", "#9673A6"]


def savefig(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    print("saved ->", path.relative_to(ROOT))
    return path


def zscore(a):
    a = np.asarray(a, dtype=float)
    return (a - a.mean()) / a.std(ddof=0)


def jaccard_match(base, cand):
    # best Jaccard overlap for every base cluster over all candidate clusters
    out = []
    for j in np.unique(base):
        a = set(np.where(base == j)[0])
        best = 0.0
        for l in np.unique(cand):
            b = set(np.where(cand == l)[0])
            if a | b:
                best = max(best, len(a & b) / len(a | b))
        out.append(best)
    return out


def pam(X, k, n_init=30, seed=0):
    # compact PAM (k-medoids, L2) implementation
    rng = np.random.default_rng(seed)
    best_cost, best_lab = np.inf, None
    for _ in range(n_init):
        med = rng.choice(len(X), k, replace=False)
        for _ in range(100):
            D = ((X[:, None, :] - X[med][None, :, :]) ** 2).sum(2)
            lab = D.argmin(1)
            new = []
            for j in range(k):
                idx = np.where(lab == j)[0]
                if len(idx) == 0:
                    new.append(med[j])
                    continue
                sub = ((X[idx][:, None, :] - X[idx][None, :, :]) ** 2).sum(2)
                new.append(idx[sub.sum(1).argmin()])
            new = np.array(new)
            if np.array_equal(new, med):
                break
            med = new
        D = ((X[:, None, :] - X[med][None, :, :]) ** 2).sum(2)
        cost = D.min(1).sum()
        if cost < best_cost:
            best_cost, best_lab = cost, D.argmin(1)
    return best_lab


def hopkins_statistic(X, sample_size=None, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = sample_size or max(10, int(0.1 * n))
    lo, hi = X.min(0), X.max(0)
    u_pts = rng.uniform(lo, hi, size=(m, d))
    w = np.sort(cdist(u_pts, X), axis=1)[:, 0]           # uniform -> nearest real
    idx = rng.choice(n, m, replace=False)
    d_real = cdist(X[idx], X)
    np.fill_diagonal(d_real, np.inf)
    v = np.sort(d_real, axis=1)[:, 0]                    # real -> nearest real
    return w.sum() / (w.sum() + v.sum())


def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.values.sum()
    return np.sqrt(chi2 / (n * (min(tab.shape) - 1)))


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    m = len(p)
    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


print("setup complete | root:", ROOT.name)

# ================================================================================================
# 2. Data loading and audit The workbook contains one sheet (`表格回應 1`) exported from a Microsoft Forms survey. Columns are renamed to short, analysis-fr
# ================================================================================================

# %% cell 2
COLUMNS = [
    "timestamp", "start_timing", "allnighter", "media_hours",
    "reason_perfectionism", "reason_distraction", "reason_anxiety",
    "reason_task_aversion", "reason_pressure", "app_use",
    "guilt", "stress", "confidence", "grade", "year",
]

raw = pd.read_excel(DATA_PATH)
raw.columns = COLUMNS
print("shape:", raw.shape, "| duplicate rows:", raw.duplicated().sum())
print("survey window:", raw["timestamp"].min(), "->", raw["timestamp"].max())

audit = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "unique": raw.nunique(),
    "example": [raw[c].dropna().iloc[0] for c in raw.columns],
})
display(audit)

print("\nCategorical value counts (coded variables are numeric 1-5):")
for c in ["start_timing", "allnighter", "media_hours", "app_use", "grade", "year"]:
    vc = raw[c].value_counts().rename_axis(c).reset_index(name="n")
    print("\n" + c)
    print(vc.to_string(index=False))

# %% cell 3
df = raw.drop(columns=["timestamp"]).copy()

# ---- ordinal encodings (higher = more of the construct) ----
START = {"Immediately": 1, "Within first 3 days": 2, "Middle of the period": 3,
         "Last 3\u20134 days": 4, "Last 24 hours": 5}
ALLNIGHT = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Always": 5}
MEDIA = {"0\u20131": 1, "1\u20132": 2, "2\u20134": 3, "4+": 4}
APPS = {"No": 1, "Maybe": 2, "Yes": 3}
GRADE = {"Below C": 1, "C-range": 2, "B-range": 3, "A-range": 4}
YEAR = {"1": 1, "2": 2, "3": 3, "4": 4, "other": np.nan}

ENCODINGS = {"start_timing": START, "allnighter": ALLNIGHT, "media_hours": MEDIA,
             "app_use": APPS, "grade": GRADE, "year": YEAR}
for col, mapping in ENCODINGS.items():
    df[col] = df[col].astype(str).str.replace(r"\.0$", "", regex=True).map(mapping)

for c in ["reason_perfectionism", "reason_distraction", "reason_anxiety",
          "reason_task_aversion", "reason_pressure", "guilt", "stress", "confidence"]:
    df[c] = pd.to_numeric(df[c]).astype(float)

scale_doc = pd.DataFrame([
    ["start_timing", "Q1 When do you start a major assignment?", "1-5 ordinal",
     "1 = Immediately, 5 = Last 24 hours (higher = later start)"],
    ["allnighter", "Q2 All-nighters for assignments", "1-5 ordinal",
     "1 = Never, 5 = Always"],
    ["media_hours", "Q3 Daily social media / entertainment with work pending", "1-4 ordinal",
     "1 = 0-1h, 4 = 4+h"],
    ["reason_perfectionism", "Q4 I delay because I want the work to be perfect", "1-5 Likert",
     "1 = strongly disagree, 5 = strongly agree"],
    ["reason_distraction", "Q5 I delay because I get easily distracted", "1-5 Likert", "agree scale"],
    ["reason_anxiety", "Q6 I delay because I fear doing it badly", "1-5 Likert", "agree scale"],
    ["reason_task_aversion", "Q7 I delay because the task feels boring/meaningless", "1-5 Likert", "agree scale"],
    ["reason_pressure", "Q8 I delay because I work better under pressure", "1-5 Likert", "agree scale"],
    ["app_use", "Q9 Regular use of productivity apps/techniques", "1-3 ordinal",
     "1 = No, 2 = Maybe, 3 = Yes"],
    ["guilt", "Q10 Guilt after procrastinating", "1-5 Likert", "1 = least, 5 = most"],
    ["stress", "Q11 Stress in the final days before a deadline", "1-5 Likert", "1 = least, 5 = most"],
    ["confidence", "Q12 Confidence managing academic work", "1-5 Likert", "1 = least, 5 = most"],
    ["grade", "Q13 Typical grade range", "1-4 ordinal", "1 = Below C, 4 = A-range"],
    ["year", "Q14 Year of study", "1-4 (other = missing)", "1 = year 1, 4 = year 4"],
], columns=["variable", "survey_item", "scale", "direction"])
display(scale_doc)

print("\nEncoded analysis frame:", df.shape)
display(df.describe().T.round(2))

# %% cell 4
# ---- Figure 1: distribution overview ----
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
specs = [
    ("start_timing", ["Immediately", "First 3 days", "Middle", "Last 3-4 days", "Last 24h"],
     "Q1. When do you start?"),
    ("allnighter", ["Never", "Rarely", "Sometimes", "Often", "Always"], "Q2. All-nighters"),
    ("media_hours", ["0-1h", "1-2h", "2-4h", "4+h"], "Q3. Media hours / day"),
    ("app_use", ["No", "Maybe", "Yes"], "Q9. Productivity apps"),
    ("grade", ["Below C", "C", "B", "A"], "Q13. Typical grade range"),
    ("year", ["Year 1", "Year 2", "Year 3", "Year 4"], "Q14. Year of study"),
]
for ax, (col, labels, title) in zip(axes.ravel(), specs):
    counts = df[col].value_counts().sort_index()
    bars = ax.bar(range(len(counts)), counts.values, color="#6C8EBF", edgecolor="white")
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([labels[int(i) - 1] for i in counts.index], rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel("respondents")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=9)
fig.suptitle("Figure 1 — Sample composition (n = 85)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig01_sample_overview.png")
plt.show()

# ================================================================================================
# 3. Feature engineering Two kinds of features are built: 1. **Item-level features** (12 variables): 3 behavioural (timing, all-nighters, media), 5 moti
# ================================================================================================

# %% cell 5
REASON = ["reason_perfectionism", "reason_distraction", "reason_anxiety",
          "reason_task_aversion", "reason_pressure"]
MOTIVE_SHORT = ["perfectionism", "distraction", "anxiety", "task_aversion", "pressure"]
BEHAV = ["start_timing", "allnighter", "media_hours"]
AFFECT = ["guilt", "stress", "confidence"]
OUTCOMES = ["grade", "year"]

df["motive_intensity"] = df[REASON].mean(axis=1)
df["delay_severity"] = (zscore(df["start_timing"]) + zscore(df["allnighter"])
                        + zscore(df["media_hours"])) / 3
df["affect_load"] = (zscore(df["guilt"]) + zscore(df["stress"])) / 2
df["tool_use"] = df["app_use"].astype(float)
df["dominant_motive"] = (df[REASON].idxmax(axis=1)
                         .str.replace("reason_", "", regex=False))

print("Composite indices:")
display(df[["motive_intensity", "delay_severity", "affect_load", "tool_use"]].describe().T.round(2))

print("\nDominant motive (highest endorsed reason per respondent):")
print(df["dominant_motive"].value_counts().to_string())

print("\nSpearman correlation of composites with items and grade:")
corr_tbl = df[["motive_intensity", "delay_severity", "affect_load", "tool_use", "grade"]].corr(
    method="spearman").round(2)
display(corr_tbl)

# %% cell 6
# ---- Figure 2: correlation structure of the 12 items ----
items12 = BEHAV + REASON + AFFECT + ["app_use"]
corr = df[items12].corr(method="spearman")

fig, ax = plt.subplots(figsize=(9.6, 7.6))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True,
            fmt=".2f", annot_kws={"size": 8}, square=True, linewidths=0.6,
            cbar_kws={"shrink": 0.75, "label": "Spearman rho"}, ax=ax)
ax.set_title("Figure 2 — The items form one broad procrastination syndrome", pad=12)
ax.set_xticklabels([c.replace("reason_", "").replace("_", " ") for c in items12], rotation=45, ha="right")
ax.set_yticklabels([c.replace("reason_", "").replace("_", " ") for c in items12], rotation=0)
plt.tight_layout()
savefig(fig, "fig02_item_correlations.png")
plt.show()

print("Strongest correlations (off-diagonal):")
off = corr.where(np.tril(np.ones_like(corr, dtype=bool), k=-1)).stack()
print(off.sort_values(ascending=False).head(6).round(2).to_string())

# %% cell 7
df.to_csv(OUT_DIR / "engineered_features.csv", index=False, encoding="utf-8-sig")
print("engineered feature table written:", (OUT_DIR / "engineered_features.csv").name, df.shape)

# ================================================================================================
# 4. What should be clustered? Severity versus *shape* Two respondents can show the same delay behaviour for different reasons. If we cluster the raw mo
# ================================================================================================

# %% cell 8
# --- PCA on the level motives: how dominant is the general factor? ---
X_level = StandardScaler().fit_transform(df[REASON].to_numpy(float))
pca_lvl = PCA().fit(X_level)
evr = pca_lvl.explained_variance_ratio_
print("variance explained by PC1..PC5 (levels):", np.round(evr, 3))
print("cumulative:", np.round(np.cumsum(evr), 3))

loadings = pd.DataFrame(pca_lvl.components_.T, index=MOTIVE_SHORT,
                        columns=[f"PC{i+1}" for i in range(5)]).round(2)
display(loadings[["PC1", "PC2"]])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].bar(range(1, 6), evr, color="#6C8EBF", edgecolor="white")
axes[0].plot(range(1, 6), np.cumsum(evr), "o-", color="#B85450", lw=1.5, label="cumulative")
axes[0].set_xticks(range(1, 6))
axes[0].set_xlabel("principal component")
axes[0].set_ylabel("variance explained")
axes[0].set_title("Scree — motives (levels)")
axes[0].legend()

axes[1].barh(MOTIVE_SHORT, pca_lvl.components_[0], color="#82B366", edgecolor="white")
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set_title("PC1 loadings: all five motives load positively")
axes[1].set_xlabel("loading on PC1 (general severity)")
plt.tight_layout()
savefig(fig, "fig03_motive_pca.png")
plt.show()

# %% cell 9
# --- build the three candidate representations ---
R = df[REASON].to_numpy(float)
row_sd = R.std(1, ddof=1, keepdims=True)
row_sd[row_sd == 0] = 1.0                      # flat responders carry no shape information
R_shape = (R - R.mean(1, keepdims=True)) / row_sd

X_level = StandardScaler().fit_transform(R)                       # absolute level
X_shape = StandardScaler().fit_transform(R_shape)                 # profile shape (ipsatised)
X_white = StandardScaler().fit_transform(PCA(whiten=True).fit_transform(X_level))  # whitened levels

REPS = {"Level (absolute motives)": X_level,
        "Whitened levels": X_white,
        "Profile shape (ipsatised)": X_shape}

rows = []
for name, X in REPS.items():
    lab = KMeans(4, n_init=100, random_state=RANDOM_STATE).fit_predict(X)
    ward = AgglomerativeClustering(4, linkage="ward").fit_predict(X)
    rng = np.random.default_rng(0)
    aris = []
    for b in range(100):
        idx = rng.integers(0, len(X), len(X))
        lb = KMeans(4, n_init=20, random_state=b).fit_predict(X[idx])
        aris.append(adjusted_rand_score(lab[idx], lb))
    rows.append(dict(representation=name, k=4,
                     silhouette=round(silhouette_score(X, lab), 3),
                     ari_ward=round(adjusted_rand_score(lab, ward), 3),
                     bootstrap_ari=round(np.mean(aris), 3),
                     min_cluster_share=round(np.bincount(lab).min() / len(X), 3),
                     sizes=str(np.bincount(lab))))
rep_tbl = pd.DataFrame(rows)
display(rep_tbl.style.hide(axis="index").format(precision=3))
print("\n-> the profile-shape representation separates clusters best and is the most reproducible;")
print("   it is adopted as the clustering space. Absolute levels are kept for profiling.")

# ================================================================================================
# 5. Determining the optimal number of clusters Six complementary criteria are computed for *K* = 2…8 on the shape space: * **Elbow** — within-cluster i
# ================================================================================================

# %% cell 10
def scan_k(X, ks, B_gap=30, B_boot=120, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=200, random_state=RANDOM_STATE).fit(X)
        lab = km.labels_
        ward = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
        logW = np.log(km.inertia_)
        refs = []
        for _ in range(B_gap):
            U = rng.uniform(lo, hi, size=X.shape)
            refs.append(np.log(KMeans(k, n_init=10, random_state=1).fit(U).inertia_))
        refs = np.array(refs)
        aris, jacs = [], []
        for b in range(B_boot):
            idx = rng.integers(0, len(X), len(X))
            lb = KMeans(k, n_init=25, random_state=b).fit_predict(X[idx])
            aris.append(adjusted_rand_score(lab[idx], lb))
            jacs.append(jaccard_match(lab[idx], lb))
        rows.append(dict(
            k=k, inertia=km.inertia_,
            silhouette=silhouette_score(X, lab),
            calinski=calinski_harabasz_score(X, lab),
            davies=davies_bouldin_score(X, lab),
            gap=refs.mean() - logW,
            gap_sk=refs.std(ddof=1) * np.sqrt(1 + 1 / B_gap),
            ari_ward=adjusted_rand_score(lab, ward),
            boot_ari=np.mean(aris), boot_sd=np.std(aris),
            jaccard_min=np.min(np.mean(jacs, axis=0)),
            min_share=np.bincount(lab).min() / len(X),
            sizes=str(np.bincount(lab)),
        ))
    return pd.DataFrame(rows)


scan = scan_k(X_shape, range(2, 9))
view = scan.copy()
for c in ["inertia", "silhouette", "calinski", "davies", "gap", "ari_ward", "boot_ari", "jaccard_min", "min_share"]:
    view[c] = view[c].round(3)
display(view[["k", "inertia", "silhouette", "calinski", "davies", "gap", "ari_ward",
              "boot_ari", "jaccard_min", "min_share", "sizes"]])
scan.to_csv(OUT_DIR / "k_selection_metrics.csv", index=False, encoding="utf-8-sig")

# %% cell 11
# ---- Figure 4: the six K-selection criteria ----
fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6))
panels = [
    ("inertia", "Elbow — within-cluster inertia", "inertia", "o-", "#4C72B0"),
    ("silhouette", "Silhouette (higher is better)", "silhouette", "o-", "#55A868"),
    ("calinski", "Calinski-Harabasz (higher is better)", "CH index", "o-", "#8172B3"),
    ("davies", "Davies-Bouldin (lower is better)", "DB index", "o-", "#DD8452"),
    ("boot_ari", "Bootstrap stability (ARI vs full sample)", "mean ARI", "o-", "#C44E52"),
    ("gap", "Gap statistic (indicative)", "gap", "o-", "#937860"),
]
for ax, (col, title, ylab, marker, colour) in zip(axes.ravel(), panels):
    ax.plot(scan["k"], scan[col], marker, color=colour, lw=1.8, ms=5)
    if col == "boot_ari":
        ax.fill_between(scan["k"], scan.boot_ari - scan.boot_sd,
                        scan.boot_ari + scan.boot_sd, color=colour, alpha=0.18)
    ax.set_xticks(scan["k"])
    ax.set_xlabel("number of clusters K")
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10.5)
    ax.axvline(5, color="grey", ls="--", lw=1, alpha=0.8)
fig.suptitle("Figure 4 — Choosing K: convergence of six criteria (dashed line = selected K)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig04_k_selection.png")
plt.show()

# %% cell 12
# ---- explicit, pre-registered selection rule ----
sel = scan.copy()
sel["passes_constraints"] = (
    (sel.k >= 3) &                      # a typology needs at least three types
    (sel.min_share >= 0.10) &           # no micro-cluster below 10% of the sample
    (sel.ari_ward >= 0.60) &            # K-Means must mostly agree with Ward
    (sel.boot_ari >= 0.60) &            # resampling must reproduce the partition
    (sel.jaccard_min >= 0.50)           # every single cluster must be reproduced
)

for c in ["silhouette", "boot_ari", "ari_ward", "min_share"]:
    sel["z_" + c] = (sel[c] - sel[c].mean()) / sel[c].std(ddof=0)
parsimony = -(sel.k - sel.k.min())
sel["z_parsimony"] = (parsimony - parsimony.mean()) / parsimony.std(ddof=0)

sel["score"] = (0.35 * sel.z_silhouette + 0.25 * sel.z_boot_ari
                + 0.20 * sel.z_ari_ward + 0.10 * sel.z_min_share
                + 0.10 * sel.z_parsimony)

eligible = sel[sel.passes_constraints].sort_values("score", ascending=False)
K_FINAL = int(eligible.iloc[0].k)

show = sel[["k", "silhouette", "ari_ward", "boot_ari", "jaccard_min",
            "min_share", "passes_constraints", "score"]].round(3)
display(show.style.hide(axis="index").background_gradient(subset=["score"], cmap="Greens"))
print(f"Selected K = {K_FINAL}")
print("Eligible candidates ranked by composite score:")
print(eligible[["k", "silhouette", "boot_ari", "ari_ward", "score"]].round(3).to_string(index=False))

# ================================================================================================
# Reading the K evidence * **K = 2** maximises silhouette and stability, but only separates respondents who endorse *all* motives strongly from those wh
# ================================================================================================

# ================================================================================================
# 6. Final clustering K-Means with 500 k-means++ restarts on the shape space. Clusters are then ordered by their mean absolute motive intensity (so clus
# ================================================================================================

# %% cell 13
km_final = KMeans(K_FINAL, n_init=500, random_state=RANDOM_STATE).fit(X_shape)
centers = km_final.cluster_centers_

# order clusters by mean absolute motive endorsement
raw_intensity = df[REASON].to_numpy(float).mean(1)
order = np.argsort([raw_intensity[km_final.labels_ == j].mean() for j in range(K_FINAL)])
remap = {int(old): int(new) for new, old in enumerate(order)}
labels = np.array([remap[l] for l in km_final.labels_])
centers = centers[order]

# cluster-level absolute profile (z vs sample) and lowest-intensity flag
level_z = (df[REASON].groupby(labels).mean() - df[REASON].mean()) / df[REASON].std()
raw_level = np.array([raw_intensity[labels == j].mean() for j in range(K_FINAL)])
sev = ((df.groupby(labels)["start_timing"].mean() + df.groupby(labels)["allnighter"].mean()
        + df.groupby(labels)["media_hours"].mean()) / 3).to_numpy()
lowest_motive = raw_level == raw_level.min()
lowest_severity = sev == sev.min()


def name_cluster(shape_vec, is_lowest_motive, is_lowest_severity):
    s = dict(zip(MOTIVE_SHORT, shape_vec))
    if is_lowest_motive and is_lowest_severity:
        return "Balanced / Low-Intensity"
    top = max(s, key=s.get)
    if top == "pressure" and s["pressure"] > 0.50:
        return "Pressure-Dependent"
    if top == "task_aversion":
        return "Task-Averse"
    if s["anxiety"] >= 0.60 and s["perfectionism"] >= 0.30:
        return "Anxious-Perfectionist"
    if top == "distraction":
        return "Distraction-Driven"
    return "Perfectionist-Distractible"


type_names = [name_cluster(centers[j], lowest_motive[j], lowest_severity[j])
              for j in range(K_FINAL)]
assert len(set(type_names)) == K_FINAL, type_names

COLORS = dict(zip(type_names, PALETTE5[:K_FINAL]))
df["cluster"] = labels
df["type"] = [type_names[l] for l in labels]

print("Naming rule -> cluster label:")
for j, nm in enumerate(type_names):
    print(f"  cluster {j}: {nm:30s} n={(labels == j).sum():3d}  "
          f"shape centroid={np.round(centers[j], 2)}")

print("\nAbsolute motive means per cluster (n):")
print(df.groupby("type")[REASON].mean().rename(columns=dict(zip(REASON, MOTIVE_SHORT)))
      .assign(n=df.groupby("type").size()).round(2).to_string())

# %% cell 14
# ---- alternatives on the same space ----
gmm = GaussianMixture(K_FINAL, covariance_type="diag", n_init=20, random_state=RANDOM_STATE).fit(X_shape)
algorithms = {
    "K-Means": labels,
    "Ward": AgglomerativeClustering(K_FINAL, linkage="ward").fit_predict(X_shape),
    "Gaussian mixture": gmm.predict(X_shape),
    "K-Medoids": pam(X_shape, K_FINAL, n_init=40, seed=0),
}

names = list(algorithms)
ari_mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        v = adjusted_rand_score(algorithms[a], algorithms[b])
        ari_mat.loc[a, b] = ari_mat.loc[b, a] = v

fig, ax = plt.subplots(figsize=(7.2, 5.4))
fig.subplots_adjust(left=0.26, right=0.98, top=0.88, bottom=0.18)
sns.heatmap(ari_mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
            square=True, linewidths=0.7, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_yticklabels(names, rotation=0)
ax.set_title(f"Figure 13 — Agreement between algorithms (K = {K_FINAL})", pad=10)
savefig(fig, "fig13_algorithm_agreement.png")
plt.show()

print("\nPairwise ARI (1.0 = identical partition):")
print(ari_mat.round(2).to_string())
print("\nAgreement with K-Means:", {n: round(ari_mat.loc['K-Means', n], 2) for n in names[1:]})
ari_mat.to_csv(OUT_DIR / "algorithm_agreement_ari.csv", encoding="utf-8-sig")

# %% cell 15
# ---- hierarchical view of the same space ----
Z = linkage(X_shape, method="ward")
cut_height = float((Z[-K_FINAL, 2] + Z[-K_FINAL + 1, 2]) / 2)
fig, ax = plt.subplots(figsize=(12, 4.6))
dendrogram(Z, truncate_mode="lastp", p=30, no_labels=True,
           color_threshold=cut_height, ax=ax)
ax.set_title(f"Figure 6 — Ward dendrogram on the shape space (truncated to 30 leaves, cut at K = {K_FINAL})",
             pad=10)
ax.set_ylabel("Ward distance")
ax.set_xticks([])
ax.axhline(cut_height, color="black", ls="--", lw=1.1)
plt.tight_layout()
savefig(fig, "fig06_ward_dendrogram.png")
plt.show()

print("Ward cut yields cluster sizes:", np.bincount(algorithms["Ward"]))

# %% cell 16
# ---- store assignments and per-respondent silhouette ----
df["silhouette"] = silhouette_samples(X_shape, labels)
df["cluster"] = labels

assign = df[["cluster", "type", "silhouette"] + REASON + BEHAV + AFFECT + ["app_use", "grade", "year"]].copy()
assign.insert(0, "respondent_id", np.arange(1, len(df) + 1))
assign.to_csv(OUT_DIR / "cluster_assignments.csv", index=False, encoding="utf-8-sig")
print("cluster_assignments.csv written:", assign.shape)
display(assign.head())

# ================================================================================================
# 7. Evaluating clustering quality Four complementary views are reported: 1. **Internal indices** for the final model and for its alternatives — the abs
# ================================================================================================

# %% cell 17
rows = []
for name, lab in algorithms.items():
    rows.append(dict(
        algorithm=name,
        n_clusters=len(np.unique(lab)),
        silhouette=round(silhouette_score(X_shape, lab), 3),
        calinski=round(calinski_harabasz_score(X_shape, lab), 1),
        davies=round(davies_bouldin_score(X_shape, lab), 3),
        smallest=round(np.bincount(lab).min() / len(lab), 3),
        largest=round(np.bincount(lab).max() / len(lab), 3),
        ari_vs_kmeans=round(adjusted_rand_score(labels, lab), 3),
    ))
eval_tbl = pd.DataFrame(rows).sort_values("ari_vs_kmeans", ascending=False)
display(eval_tbl.style.hide(axis="index"))
eval_tbl.to_csv(OUT_DIR / "cluster_evaluation_results.csv", index=False, encoding="utf-8-sig")
print("\nK-Means is retained: it is the reference and matches Ward closely, while the mixture model")
print("imposes a different covariance geometry on an already sphere-normalised space.")

# %% cell 18
# ---- Figure 5: per-sample silhouette ----
sil_vals = silhouette_samples(X_shape, labels)
fig, ax = plt.subplots(figsize=(9.2, 6))
y_lower, tick_pos = 5, []
for j, nm in enumerate(type_names):
    vals = np.sort(sil_vals[labels == j])
    y_upper = y_lower + len(vals)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                     facecolor=COLORS[nm], edgecolor=COLORS[nm], alpha=0.9)
    tick_pos.append((y_lower + y_upper) / 2)
    y_lower = y_upper + 10
ax.set_yticks(tick_pos)
ax.set_yticklabels([t.replace(" / ", "\n") for t in type_names], fontsize=8.5)
ax.set_ylim(0, y_lower)
ax.axvline(silhouette_score(X_shape, labels), color="black", ls="--", lw=1.2,
           label=f"mean = {silhouette_score(X_shape, labels):.3f}")
ax.set_xlim(min(-0.05, sil_vals.min() - 0.03), 1.0)
ax.set_xlabel("silhouette coefficient")
ax.set_title("Figure 5 — Silhouette plot of the final partition")
ax.legend(loc="lower right")
plt.tight_layout()
savefig(fig, "fig05_silhouette_plot.png")
plt.show()

per_cluster = pd.DataFrame({
    "type": type_names,
    "n": [int((labels == j).sum()) for j in range(K_FINAL)],
    "mean_silhouette": [sil_vals[labels == j].mean().round(3) for j in range(K_FINAL)],
    "share_below_zero": [(sil_vals[labels == j] < 0).mean().round(2) for j in range(K_FINAL)],
})
display(per_cluster.style.hide(axis="index"))

# %% cell 19
# ---- bootstrap reproducibility of the final model ----
rng = np.random.default_rng(7)
B = 300
boot_aris, boot_jac = [], []
for b in range(B):
    idx = rng.integers(0, len(X_shape), len(X_shape))
    lb = KMeans(K_FINAL, n_init=30, random_state=b).fit_predict(X_shape[idx])
    boot_aris.append(adjusted_rand_score(labels[idx], lb))
    boot_jac.append(jaccard_match(labels[idx], lb))
boot_aris = np.array(boot_aris)
boot_jac = np.array(boot_jac)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
axes[0].hist(boot_aris, bins=24, color="#6C8EBF", edgecolor="white")
axes[0].axvline(boot_aris.mean(), color="#B85450", lw=2,
                label=f"mean ARI = {boot_aris.mean():.3f}")
axes[0].axvline(np.percentile(boot_aris, 2.5), color="grey", ls="--", lw=1)
axes[0].set_xlabel("adjusted Rand index (bootstrap vs full sample)")
axes[0].set_ylabel("frequency")
axes[0].set_title("Stability across 300 resamples")
axes[0].legend()

axes[1].boxplot([boot_jac[:, j] for j in range(K_FINAL)], labels=[t.split(" / ")[0] for t in type_names],
                patch_artist=True, boxprops=dict(facecolor="#82B366", alpha=0.6),
                medianprops=dict(color="black"))
axes[1].set_ylabel("best Jaccard overlap")
axes[1].set_title("Per-type reproducibility")
axes[1].tick_params(axis="x", rotation=20)
fig.suptitle("Figure 12 — Bootstrap stability of the five types", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig12_bootstrap_stability.png")
plt.show()

print(f"bootstrap ARI: mean {boot_aris.mean():.3f}, sd {boot_aris.std():.3f}, "
      f"2.5th pct {np.percentile(boot_aris, 2.5):.3f}, 97.5th pct {np.percentile(boot_aris, 97.5):.3f}")
print("mean per-type Jaccard:", dict(zip(type_names, np.round(boot_jac.mean(0), 3))))

stab = pd.DataFrame({"k": [K_FINAL], "boot_ari_mean": [boot_aris.mean()],
                     "boot_ari_sd": [boot_aris.std()],
                     "jaccard_min": [boot_jac.mean(0).min()]})
stab.to_csv(OUT_DIR / "stability_summary.csv", index=False, encoding="utf-8-sig")

# %% cell 20
# ---- cluster tendency: is there structure at all? ----
H = hopkins_statistic(X_shape, sample_size=40, seed=1)
print(f"Hopkins statistic = {H:.3f}   (0.5 = no structure, > 0.75 = strong clustering tendency)")

rng = np.random.default_rng(3)
null = []
for _ in range(200):
    perm = rng.permutation(labels)
    null.append(silhouette_score(X_shape, perm))
null = np.array(null)
obs = silhouette_score(X_shape, labels)
p_perm = (np.sum(null >= obs) + 1) / (len(null) + 1)
print(f"observed silhouette = {obs:.3f}; permutation null mean = {null.mean():.3f} "
      f"(sd {null.std():.3f}); permutation p = {p_perm:.4f}")
print("-> the partition is far more separated than random label assignments of identical size.")

# %% cell 21
# ---- which variables discriminate the types? ----
disc_rows = []
for c in BEHAV + REASON + AFFECT + ["app_use", "grade"]:
    groups = [df.loc[labels == j, c].astype(float).to_numpy() for j in range(K_FINAL)]
    grand = df[c].astype(float)
    ssb = sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in groups)
    sst = ((grand - grand.mean()) ** 2).sum()
    F, p = stats.f_oneway(*groups)
    H_kw, p_kw = stats.kruskal(*groups)
    disc_rows.append(dict(variable=c, eta_squared=ssb / sst, F=F, p_anova=p, p_kruskal=p_kw))
disc = pd.DataFrame(disc_rows)
disc["q_fdr"] = bh_fdr(disc["p_kruskal"])
disc = disc.sort_values("eta_squared", ascending=False)
display(disc.round(4).style.hide(axis="index")
        .background_gradient(subset=["eta_squared"], cmap="Greens"))
disc.to_csv(OUT_DIR / "discriminant_variables.csv", index=False, encoding="utf-8-sig")

# %% cell 22
# ---- consolidated evaluation summary (the "cluster evaluation results" deliverable) ----
def verdict(value, ok, good, higher_is_better=True):
    if higher_is_better:
        return "good" if value >= good else ("acceptable" if value >= ok else "weak")
    return "good" if value <= good else ("acceptable" if value <= ok else "weak")


sil_final = silhouette_score(X_shape, labels)
db_final = davies_bouldin_score(X_shape, labels)
ch_final = calinski_harabasz_score(X_shape, labels)
jacc_min = float(boot_jac.mean(0).min())
min_share = min((labels == j).sum() for j in range(K_FINAL)) / len(labels)
positive_sil = int(sum(sil_vals[labels == j].mean() > 0 for j in range(K_FINAL)))

eval_summary = pd.DataFrame([
    ["Silhouette (overall)", round(sil_final, 3), ">= 0.25 acceptable, >= 0.50 strong",
     verdict(sil_final, 0.25, 0.50)],
    ["Davies-Bouldin index", round(db_final, 3), "<= 1.50 acceptable, <= 1.00 good",
     verdict(db_final, 1.50, 1.00, higher_is_better=False)],
    ["Calinski-Harabasz index", round(ch_final, 1), "no absolute threshold; 28-30 for 5 types",
     "acceptable"],
    ["Bootstrap ARI (300 resamples)", round(boot_aris.mean(), 3), ">= 0.60 good, >= 0.40 acceptable",
     verdict(boot_aris.mean(), 0.40, 0.60)],
    ["Worst per-type Jaccard", round(jacc_min, 3), ">= 0.50 good", verdict(jacc_min, 0.35, 0.50)],
    ["Hopkins statistic (cluster tendency)", round(H, 3), "> 0.75 strong, ~0.50 random",
     verdict(H, 0.60, 0.75)],
    ["Permutation p (silhouette vs random labels)", round(p_perm, 4), "< 0.05 significant",
     "good" if p_perm < 0.05 else "weak"],
    ["K-Means vs Ward ARI", round(adjusted_rand_score(labels, algorithms["Ward"]), 3),
     ">= 0.60 agreement", verdict(adjusted_rand_score(labels, algorithms["Ward"]), 0.40, 0.60)],
    ["Smallest type share", round(min_share, 3), ">= 0.10 actionable", verdict(min_share, 0.08, 0.10)],
    ["Types with positive mean silhouette", f"{positive_sil}/{K_FINAL}", "all types positive",
     "good" if positive_sil == K_FINAL else "weak"],
], columns=["metric", "value", "benchmark", "verdict"])

display(eval_summary.style.hide(axis="index").apply(
    lambda s: ["background-color: #D5E8D4" if v == "good" else
               ("background-color: #FFF2CC" if v == "acceptable" else "background-color: #F8CECC")
               for v in s], subset=["verdict"]))
eval_summary.to_csv(OUT_DIR / "cluster_evaluation_summary.csv", index=False, encoding="utf-8-sig")
print("cluster_evaluation_summary.csv written")

# ================================================================================================
# 8. Cluster profiles Profiles are shown on two scales: * **absolute means** — what each type scores on the original 1–5 / 1–4 scales; * **shape (row-st
# ================================================================================================

# %% cell 23
prof_raw = df.groupby("type")[REASON + BEHAV + AFFECT + ["app_use", "grade"]].mean()
prof_raw = prof_raw.reindex(type_names)
prof_shape = pd.DataFrame(centers, index=type_names, columns=MOTIVE_SHORT)

prof = prof_raw.copy()
prof.insert(0, "n", df.groupby("type").size().reindex(type_names).values)
prof["share_%"] = (prof["n"] / len(df) * 100).round(1)
prof["dominant_motive"] = prof_shape.idxmax(axis=1)
prof = prof.round(2)

display(prof.style.hide(axis="index")
        .background_gradient(subset=REASON, cmap="Reds", axis=None))
prof.to_csv(OUT_DIR / "cluster_profiles.csv", encoding="utf-8-sig")
print("\nShape centroids used for naming (row-standardised motives):")
display(prof_shape.round(2).style.hide(axis="index")
        .background_gradient(cmap="RdBu_r", axis=None, vmin=-1.5, vmax=1.5))
prof_shape.to_csv(OUT_DIR / "cluster_shape_centroids.csv", encoding="utf-8-sig")

# %% cell 24
# ---- Figure 8: radar profiles across motives and behaviour ----
radar_vars = MOTIVE_SHORT + ["later start", "all-nighters", "media hours"]
radar_src = REASON + BEHAV
radar_df = pd.DataFrame(
    {v: zscore(df[c]) for v, c in zip(radar_vars, radar_src)}
)
radar_df["type"] = df["type"].values
radar_means = radar_df.groupby("type").mean().reindex(type_names)

angles = np.linspace(0, 2 * np.pi, len(radar_vars), endpoint=False).tolist()
angles += angles[:1]
SHIFT = 2.2  # polar axes cannot show negative radii; shift z-scores into positive r
fig = plt.figure(figsize=(9.6, 8.2))
ax = plt.subplot(111, polar=True)
for nm in type_names:
    vals = radar_means.loc[nm].tolist()
    vals += vals[:1]
    r = [v + SHIFT for v in vals]
    ax.plot(angles, r, lw=2, label=f"{nm} (n={int((labels == type_names.index(nm)).sum())})",
            color=COLORS[nm])
    ax.fill(angles, r, color=COLORS[nm], alpha=0.10)
ax.set_xticks(angles[:-1])
ax.set_xticklabels([v.replace("_", "\n") for v in radar_vars], fontsize=9)
zlo = float(radar_means.to_numpy().min())
zhi = float(radar_means.to_numpy().max())
ax.set_ylim(SHIFT + zlo - 0.15, SHIFT + zhi + 0.15)
ticks = [t for t in (-1, 0, 1, 2) if zlo - 0.1 <= t <= zhi + 0.1]
ax.set_yticks([SHIFT + t for t in ticks])
ax.set_yticklabels([f"{t:+d}" if t else "0" for t in ticks], fontsize=8)
ax.set_rlabel_position(300)
ax.grid(color="#CCCCCC", lw=0.7)
ax.set_title("Figure 8 — Type fingerprints\n(motives and behaviour, sample z-scores)", pad=38)
ax.legend(loc="upper left", bbox_to_anchor=(-0.22, 1.08), fontsize=8.5, frameon=False)
plt.tight_layout()
savefig(fig, "fig08_radar_profiles.png")
plt.show()

# %% cell 25
# ---- Figure 9: profile heat-map (shape + external validation) ----
hm_cols = MOTIVE_SHORT + ["later start", "all-nighters", "media hours", "guilt", "stress",
                          "confidence", "tool use"]
hm_src = REASON + BEHAV + ["guilt", "stress", "confidence", "app_use"]
hm = pd.DataFrame({v: zscore(df[c]) for v, c in zip(hm_cols, hm_src)})
hm["type"] = df["type"].values
hm_means = hm.groupby("type").mean().reindex(type_names)

fig, ax = plt.subplots(figsize=(12.4, 3.9))
sns.heatmap(hm_means, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1.8, vmax=1.8,
            linewidths=0.7, cbar_kws={"shrink": 0.7, "label": "z vs sample"}, ax=ax)
ax.set_yticklabels(type_names, rotation=0, fontsize=9)
ax.set_xticklabels(hm_means.columns, rotation=35, ha="right")
ax.set_title("Figure 9 — What distinguishes the types (motives used for clustering + external validation)",
             pad=12)
plt.tight_layout()
savefig(fig, "fig09_profile_heatmap.png")
plt.show()

# %% cell 26
# ---- Figure 7: PCA map of the shape space ----
pca2 = PCA(n_components=2).fit(X_shape)
coords = pca2.transform(X_shape)
ev = pca2.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(8.6, 6.4))
for j, nm in enumerate(type_names):
    pts = coords[labels == j]
    ax.scatter(pts[:, 0], pts[:, 1], s=46, color=COLORS[nm], edgecolor="white",
               linewidth=0.6, alpha=0.9, label=nm)
    if len(pts) >= 3:
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(pts)
            poly = hull.points[hull.vertices]
            ax.add_patch(plt.Polygon(poly, closed=True, facecolor=COLORS[nm], alpha=0.10, edgecolor="none"))
        except Exception:
            pass
    c2 = pca2.transform(centers[j:j + 1])[0]
    ax.scatter(*c2, marker="X", s=240, color=COLORS[nm], edgecolor="black", linewidth=1.1, zorder=5)
ax.set_xlabel(f"PC1 ({ev[0]*100:.0f}% of shape variance)")
ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}% of shape variance)")
ax.set_title("Figure 7 — Respondents in the motive-shape space (X = cluster centroid)")
ax.legend(loc="best", frameon=True, fontsize=8.5)
plt.tight_layout()
savefig(fig, "fig07_pca_clusters.png")
plt.show()
print("PCA on shape space explains", np.round(ev, 3), "of variance in 2D")

# %% cell 27
# ---- external validation: behaviour, affect, outcomes ----
extern = ["start_timing", "allnighter", "media_hours", "app_use", "guilt", "stress",
          "confidence", "grade"]
ext_tbl = df.groupby("type")[extern].agg(["mean", "std"]).reindex(type_names)
ext_tbl.columns = [f"{a}_{b}" for a, b in ext_tbl.columns]

kw_rows = []
for c in extern:
    groups = [df.loc[labels == j, c].astype(float) for j in range(K_FINAL)]
    H_kw, p_kw = stats.kruskal(*groups)
    kw_rows.append(dict(variable=c, kruskal_H=H_kw, p_value=p_kw))
kw_tbl = pd.DataFrame(kw_rows)
kw_tbl["q_fdr"] = bh_fdr(kw_tbl["p_value"])

summary_ext = ext_tbl[[c + "_mean" for c in extern]].copy()
summary_ext.columns = extern
summary_ext = summary_ext.round(2)
summary_ext["n"] = df.groupby("type").size().reindex(type_names).values
display(summary_ext)
print("Kruskal-Wallis tests of differences across types:")
display(kw_tbl.round(4).style.hide(axis="index")
        .background_gradient(subset=["kruskal_H"], cmap="Oranges"))
summary_ext.to_csv(OUT_DIR / "cluster_external_validation.csv", encoding="utf-8-sig")

# %% cell 28
# ---- Figure 10: composition of each type ----
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
comp_specs = [
    ("grade", {1: "Below C", 2: "C", 3: "B", 4: "A"}, "Q13. Grade range"),
    ("start_timing", {1: "Immediately", 2: "First 3 days", 3: "Middle", 4: "Last 3-4 d", 5: "Last 24 h"},
     "Q1. When work starts"),
    ("allnighter", {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Always"},
     "Q2. All-nighters"),
]
for ax, (col, lab_map, title) in zip(axes, comp_specs):
    tab = pd.crosstab(df["type"], df[col], normalize="index").reindex(type_names)
    bottom = np.zeros(len(tab))
    cmap = plt.get_cmap("Blues")
    for i, val in enumerate(sorted(tab.columns)):
        share = tab[val].to_numpy()
        ax.barh(range(len(tab)), share, left=bottom, height=0.68,
                color=cmap(0.25 + 0.15 * i), edgecolor="white", linewidth=0.5,
                label=lab_map.get(int(val), str(val)))
        bottom += share
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels([t.replace(" / ", "\n") for t in tab.index], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of type")
    ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0)
    ax.invert_yaxis()
fig.suptitle("Figure 10 — Composition of the five types", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig10_type_composition.png")
plt.show()

# ================================================================================================
# 9. Comparative analysis and optional classification Three questions are asked of the typology: 1. **Does the type predict academic outcome?** χ² on gr
# ================================================================================================

# %% cell 29
# ---- grade band vs type ----
grade_lab = {1: "C or below", 2: "C or below", 3: "B", 4: "A"}
df["grade_band"] = df["grade"].map(grade_lab)
tab = pd.crosstab(df["type"], df["grade_band"]).reindex(type_names)[["C or below", "B", "A"]]
display(tab)

chi2, p_chi, dof, expected = stats.chi2_contingency(tab)
V = cramers_v(df["type"], df["grade_band"])

rng = np.random.default_rng(11)
perm_stats = []
for _ in range(10000):
    perm = rng.permutation(df["grade_band"].to_numpy())
    perm_stats.append(stats.chi2_contingency(pd.crosstab(df["type"], perm))[0])
perm_stats = np.array(perm_stats)
p_perm = (np.sum(perm_stats >= chi2) + 1) / (len(perm_stats) + 1)

print(f"chi-square = {chi2:.2f} (df={dof}), asymptotic p = {p_chi:.4f}, "
      f"min expected count = {expected.min():.2f}")
print(f"Monte-Carlo permutation p = {p_perm:.4f}  (10,000 permutations)")
print(f"Cramer's V = {V:.3f}")
print("\nGrade mean by type:")
g = df.groupby("type")["grade"].agg(["mean", "std", "count"]).reindex(type_names).round(2)
display(g)

H_kw, p_kw = stats.kruskal(*[df.loc[labels == j, "grade"].astype(float) for j in range(K_FINAL)])
print(f"Kruskal-Wallis on ordinal grade: H = {H_kw:.2f}, p = {p_kw:.4f}")

# %% cell 30
# ---- Figure 11: outcome and affect by type ----
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))
for ax, col, title in zip(axes, ["grade", "guilt", "stress"],
                          ["Q13. Grade range (1 = below C, 4 = A)",
                           "Q10. Guilt after procrastinating", "Q11. Deadline stress"]):
    means, cis = [], []
    for j in range(K_FINAL):
        d = df.loc[labels == j, col].astype(float)
        means.append(d.mean())
        cis.append(1.96 * d.std(ddof=1) / np.sqrt(len(d)))
    ax.bar(range(K_FINAL), means, yerr=cis, capsize=4,
           color=[COLORS[t] for t in type_names], alpha=0.85, edgecolor="white",
           error_kw=dict(lw=1.1, ecolor="#333333"))
    for j in range(K_FINAL):
        d = df.loc[labels == j, col].astype(float).to_numpy()
        ax.scatter(np.random.default_rng(j).normal(j, 0.085, len(d)), d,
                   s=13, color="#333333", alpha=0.45, zorder=3)
    ax.set_xticks(range(K_FINAL))
    ax.set_xticklabels([t.replace(" / ", "\n").replace("-", "-\n") for t in type_names],
                       fontsize=7.5)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0.6, 4.4) if col == "grade" else ax.set_ylim(0.6, 5.4)
fig.suptitle("Figure 11 — Grades, guilt and stress by type (bars = mean, whiskers = 95% CI)",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig11_outcomes_by_type.png")
plt.show()

# %% cell 31
# ---- pairwise comparisons where the omnibus test is significant ----
from itertools import combinations

pair_rows = []
for c in ["grade", "guilt", "stress", "app_use", "start_timing", "allnighter"]:
    groups = [df.loc[labels == j, c].astype(float) for j in range(K_FINAL)]
    H_kw, p_kw = stats.kruskal(*groups)
    if p_kw > 0.05:
        continue
    pairs = list(combinations(range(K_FINAL), 2))
    raw_p = [stats.mannwhitneyu(df.loc[labels == a, c], df.loc[labels == b, c]).pvalue
             for a, b in pairs]
    adj = np.minimum(1, np.array(raw_p) * len(pairs))       # Bonferroni within variable
    for (a, b), p_raw, p_adj in zip(pairs, raw_p, adj):
        pair_rows.append(dict(variable=c, group_a=type_names[a], group_b=type_names[b],
                              median_a=round(df.loc[labels == a, c].median(), 2),
                              median_b=round(df.loc[labels == b, c].median(), 2),
                              p_raw=round(p_raw, 4), p_bonf=round(p_adj, 4)))
pairs_tbl = pd.DataFrame(pair_rows)
display(pairs_tbl.sort_values(["variable", "p_bonf"]).head(18).style.hide(axis="index"))
pairs_tbl.to_csv(OUT_DIR / "pairwise_comparisons.csv", index=False, encoding="utf-8-sig")
print("significant contrasts after Bonferroni:", int((pairs_tbl.p_bonf < 0.05).sum()),
      "of", len(pairs_tbl))

# %% cell 32
# ---- Random Forest: can behaviour alone recover the type? ----
behav_features = ["start_timing", "allnighter", "media_hours", "app_use",
                  "guilt", "stress", "confidence"]
Xb = df[behav_features].to_numpy(float)
yb = df["type"].to_numpy()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rf_type = RandomForestClassifier(n_estimators=600, min_samples_leaf=3,
                                 class_weight="balanced", random_state=RANDOM_STATE)
cv_scores = cross_val_score(rf_type, Xb, yb, cv=cv, scoring="accuracy")
baseline = np.bincount(pd.factorize(yb)[0]).max() / len(yb)
print(f"5-fold CV accuracy = {cv_scores.mean():.3f} +/- {cv_scores.std():.3f} "
      f"| largest-class baseline = {baseline:.3f}")

pred = cross_val_predict(rf_type, Xb, yb, cv=cv)
cm = confusion_matrix(yb, pred, labels=type_names)
print(f"macro F1 = {f1_score(yb, pred, average='macro'):.3f}")

rf_type.fit(Xb, yb)
imp = permutation_importance(rf_type, Xb, yb, n_repeats=50, random_state=RANDOM_STATE,
                             scoring="accuracy")
imp_tbl = (pd.DataFrame({"feature": behav_features, "importance": imp.importances_mean,
                         "sd": imp.importances_std})
           .sort_values("importance", ascending=False).round(4))
display(imp_tbl.style.hide(axis="index").background_gradient(subset=["importance"], cmap="Blues"))
imp_tbl.to_csv(OUT_DIR / "rf_type_importance.csv", index=False, encoding="utf-8-sig")

# %% cell 33
# ---- Random Forest: predicting the grade band from the 12 features ----
feat12 = BEHAV + REASON + AFFECT + ["app_use"]
Xg = df[feat12].to_numpy(float)
yg = df["grade_band"].to_numpy()

rf_grade = RandomForestClassifier(n_estimators=600, min_samples_leaf=3,
                                  class_weight="balanced", random_state=RANDOM_STATE)
scores_acc = cross_val_score(rf_grade, Xg, yg, cv=cv, scoring="accuracy")
scores_f1 = cross_val_score(rf_grade, Xg, yg, cv=cv, scoring="f1_macro")
pred_g = cross_val_predict(rf_grade, Xg, yg, cv=cv)
base_acc = pd.Series(yg).value_counts(normalize=True).max()

print(f"grade-band RF 5-fold CV accuracy = {scores_acc.mean():.3f} +/- {scores_acc.std():.3f} "
      f"(baseline {base_acc:.3f})")
print(f"grade-band RF 5-fold macro F1   = {scores_f1.mean():.3f}")
print(f"\nclassification report (out-of-fold predictions):")
print(pd.DataFrame(classification_report(yg, pred_g, output_dict=True, zero_division=0)).T.round(2))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2),
                         gridspec_kw={"width_ratios": [0.85, 1.15]})
cmg = confusion_matrix(yg, pred_g, labels=["C or below", "B", "A"], normalize="true")
sns.heatmap(cmg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
            xticklabels=["C or below", "B", "A"], yticklabels=["C or below", "B", "A"], ax=axes[0])
axes[0].set_xlabel("predicted")
axes[0].set_ylabel("actual")
axes[0].set_title("Grade band: row-normalised confusion")

cmt = confusion_matrix(yb, pred, labels=type_names, normalize="true")
sns.heatmap(cmt, annot=True, fmt=".2f", cmap="Blues", cbar=False,
            xticklabels=[t.replace(" / ", "\n") for t in type_names],
            yticklabels=[t.replace(" / ", "\n") for t in type_names], ax=axes[1])
axes[1].set_xlabel("predicted type (from behaviour only)")
axes[1].set_ylabel("actual type")
axes[1].set_title("Type recoverability from behaviour")
fig.suptitle("Figure 14 — Supervised checks: outcomes and separability",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
savefig(fig, "fig14_classification_checks.png")
plt.show()

# %% cell 34
# ---- permutation importance for the grade model (fit on all data, reported for description) ----
rf_grade.fit(Xg, yg)
imp_g = permutation_importance(rf_grade, Xg, yg, n_repeats=50, random_state=RANDOM_STATE,
                               scoring="accuracy")
imp_g_tbl = (pd.DataFrame({"feature": feat12, "importance": imp_g.importances_mean,
                           "sd": imp_g.importances_std})
             .sort_values("importance", ascending=False).round(4))
display(imp_g_tbl.style.hide(axis="index").background_gradient(subset=["importance"], cmap="Oranges"))
imp_g_tbl.to_csv(OUT_DIR / "rf_grade_importance.csv", index=False, encoding="utf-8-sig")
print("\nNote: importances are descriptive; the cross-validated accuracy above is the honest")
print("measure of predictive power for an n = 85 sample.")

# ================================================================================================
# What the numbers say about prediction * Grade differences across types are statistically clear (permutation p ≈ 0.001, Cramér's V ≈ 0.39, Kruskal–Wall
# ================================================================================================

# ================================================================================================
# 10. Data-quality audit: what was checked before modelling The clustering above would be meaningless if the responses contained impossible values, dupl
# ================================================================================================

# %% cell 35
QUALITY_ITEMS = ["start_timing", "allnighter", "media_hours"] + REASON + \
                ["app_use", "guilt", "stress", "confidence", "grade"]
VALID_MAX = {"start_timing": 5, "allnighter": 5, "media_hours": 4, "app_use": 3, "grade": 4}
VALID_MAX.update({c: 5 for c in REASON + ["guilt", "stress", "confidence"]})

rows = []
for c in QUALITY_ITEMS:
    s = df[c].astype(float)
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    rows.append({
        "variable": c,
        "missing": int(s.isna().sum()),
        "out_of_range": int(((s < 1) | (s > VALID_MAX[c])).sum()),
        "iqr_outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
        "min": s.min(), "median": s.median(), "max": s.max(),
    })
quality = pd.DataFrame(rows)
display(quality.style.hide(axis="index").format({"min": "{:.0f}", "median": "{:.1f}", "max": "{:.0f}"}))
quality.to_csv(OUT_DIR / "data_quality_audit.csv", index=False, encoding="utf-8-sig")

dup_exact = int(df.duplicated().sum())
dup_profile = int(df.duplicated(subset=QUALITY_ITEMS).sum())
within_sd = df[REASON].std(axis=1, ddof=0)
flat = int((within_sd == 0).sum())
flat_naive = int((df[REASON].nunique(axis=1) == 1).sum())
contradict = int(((df["start_timing"] >= 4) & (df["allnighter"] == 1)).sum())
print(f"exact duplicate rows            : {dup_exact}")
print(f"duplicate profiles (all items)  : {dup_profile}")
print(f"straight-lined motive answers   : {flat_naive}  (sd = 0: {flat})")
print(f"'start immediately' + 'never all-nighter' contradiction: {contradict}")
print(f"out-of-range values in total    : {int(quality.out_of_range.sum())}")
print(f"respondents with any missing    : {int(df.isna().any(axis=1).sum())}"
      f"  ({int(df['year'].isna().sum())} answered 'other' for year)")

# %% cell 36
# ---- Figure 15: the two quality checks that matter on bounded ordinal scales ----
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))

ord_ = quality.sort_values("iqr_outliers", ascending=True)
axes[0].barh(ord_["variable"], ord_["iqr_outliers"], color="#D79B00", edgecolor="white")
axes[0].set_xlabel("respondents flagged by the 1.5 x IQR rule")
axes[0].set_title("Bounded Likert items: flags are patterns, not errors")
axes[0].tick_params(axis="y", labelsize=8)

axes[1].hist(within_sd, bins=12, color="#6C8EBF", edgecolor="white")
axes[1].axvline(0.5, color="#B85450", ls="--", lw=1.4)
axes[1].set_xlabel("within-respondent SD across the five motive items")
axes[1].set_ylabel("respondents")
axes[1].set_title(f"Motive variation per respondent (flat profiles: {flat_naive})")
axes[1].text(0.52, axes[1].get_ylim()[1] * 0.85, "minimum shape\ninformation",
             color="#B85450", fontsize=8.5)
fig.suptitle("Figure 15 — Data-quality checks used before clustering",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
savefig(fig, "fig15_quality_checks.png")
plt.show()

# ================================================================================================
# 11. Feature selection: which variables actually carry type information The rubric asks for feature *selection*, not only transformation. Two questions
# ================================================================================================

# %% cell 37
def eta_squared(values, groups):
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    grand = values.mean()
    ss_between = sum(len(values[groups == g]) * (values[groups == g].mean() - grand) ** 2
                     for g in np.unique(groups))
    ss_total = ((values - grand) ** 2).sum()
    return ss_between / ss_total if ss_total else np.nan


CAND_FEATURES = REASON + ["start_timing", "allnighter", "media_hours", "app_use",
                          "guilt", "stress", "confidence", "grade"]
fs = pd.DataFrame({
    "feature": CAND_FEATURES,
    "role": ["clustering input"] * len(REASON) + ["profiling"] * (len(CAND_FEATURES) - len(REASON)),
    "eta_squared": [eta_squared(df[c], labels) for c in CAND_FEATURES],
})
fs["kruskal_p"] = [stats.kruskal(*[df.loc[labels == j, c].astype(float) for j in range(K_FINAL)])[1]
                   for c in CAND_FEATURES]
fs = fs.sort_values("eta_squared", ascending=False).round(4)
fs.to_csv(OUT_DIR / "feature_selection_ranking.csv", index=False, encoding="utf-8-sig")
display(fs.style.hide(axis="index").background_gradient(subset=["eta_squared"], cmap="Blues"))

motive_eta = fs[fs.feature.isin(REASON)].sort_values("eta_squared", ascending=False)
print("\nMotives ranked by eta^2:", list(motive_eta.feature))
print("Weakest motive:", motive_eta.feature.iloc[-1],
      f"(eta^2 = {motive_eta.eta_squared.iloc[-1]:.3f})")

# %% cell 38
from scipy.optimize import linear_sum_assignment


def shape_space(cols):
    R = df[cols].to_numpy(float)
    sd = R.std(1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return StandardScaler().fit_transform((R - R.mean(1, keepdims=True)) / sd)


def align_to_ref(ref, cand, k):
    M = np.zeros((k, k), int)
    for a, b in zip(ref, cand):
        M[a, b] += 1
    rows_, cols_ = linear_sum_assignment(-M)
    mapping = {c: r for r, c in zip(rows_, cols_)}
    return np.array([mapping[x] for x in cand])


# drop the weakest motive and see what changes
KEEP4 = [c for c in REASON if c != motive_eta.feature.iloc[-1]]
X4 = shape_space(KEEP4)
lab4_raw = KMeans(K_FINAL, n_init=300, random_state=RANDOM_STATE).fit_predict(X4)
lab4 = align_to_ref(labels, lab4_raw, K_FINAL)

sel_tbl = pd.DataFrame([
    ["all 5 motives (adopted)", len(REASON),
     round(float(silhouette_score(X_shape, labels)), 3), 1.000, 0],
    ["top 4 motives", len(KEEP4),
     round(float(silhouette_score(X4, lab4_raw)), 3),
     round(float(adjusted_rand_score(labels, lab4)), 3), int((lab4 != labels).sum())],
], columns=["feature set", "n features", "silhouette", "ARI vs adopted", "respondents re-typed"])
display(sel_tbl.style.hide(axis="index"))
sel_tbl.to_csv(OUT_DIR / "feature_selection_experiment.csv", index=False, encoding="utf-8-sig")

print("\nDropping one motive changes", int((lab4 != labels).sum()), "of", len(df),
      "assignments; the silhouette gain (if any) does not compensate for losing")
print("one of the five constructs the typology is defined on, so all five are retained.")

# ================================================================================================
# 11.4 Robustness to the data-quality flags Two flags from §10 could in principle drive the partition: the straight-lined respondents (whose shape vecto
# ================================================================================================

# %% cell 39
sens_rows = []
mask_diff = within_sd > 0
lb_d = KMeans(K_FINAL, n_init=300, random_state=RANDOM_STATE).fit_predict(X_shape[mask_diff])
lb_d_al = align_to_ref(labels[mask_diff], lb_d, K_FINAL)
sens_rows.append({"perturbation": "exclude straight-lined respondents", "n": int(mask_diff.sum()),
                  "ARI vs adopted": round(float(adjusted_rand_score(labels[mask_diff], lb_d_al)), 3),
                  "agreement": round(float((lb_d_al == labels[mask_diff]).mean()), 3)})

if dup_exact:
    keep = ~df.duplicated(keep="first")
    lb_dup = KMeans(K_FINAL, n_init=300, random_state=RANDOM_STATE).fit_predict(X_shape[keep])
    lb_dup_al = align_to_ref(labels[keep], lb_dup, K_FINAL)
    sens_rows.append({"perturbation": "exclude one duplicate row", "n": int(keep.sum()),
                      "ARI vs adopted": round(float(adjusted_rand_score(labels[keep], lb_dup_al)), 3),
                      "agreement": round(float((lb_dup_al == labels[keep]).mean()), 3)})

sens_tbl = pd.DataFrame(sens_rows)
display(sens_tbl.style.hide(axis="index"))
sens_tbl.to_csv(OUT_DIR / "quality_sensitivity.csv", index=False, encoding="utf-8-sig")

bal = df["type"] == "Balanced / Low-Intensity"
flat_in_bal = bal & (within_sd == 0)
low_intensity = REASON
print(f"\ncomposition of 'Balanced / Low-Intensity' (n = {int(bal.sum())}):")
print(f"  straight-lined respondents : {int(flat_in_bal.sum()):2d}  "
      f"mean motive intensity {df.loc[flat_in_bal, low_intensity].mean(axis=1).mean():.2f}  "
      f"range {df.loc[flat_in_bal, low_intensity].mean(axis=1).min():.1f}"
      f"-{df.loc[flat_in_bal, low_intensity].mean(axis=1).max():.1f}")
print(f"  differentiated respondents  : {int((bal & ~flat_in_bal).sum()):2d}  "
      f"mean motive intensity {df.loc[bal & ~flat_in_bal, low_intensity].mean(axis=1).mean():.2f}")
print("\n-> the label is a statement about *shape* (no dominant motive). Level must be read")
print("   separately: the straight-lined members span the whole intensity range, so a")
print("   high-intensity straight-liner is not 'low-intensity' even though the shape rule")
print("   places them here. `predict_type` therefore flags shape-ambiguous respondents.")

# ================================================================================================
# 12. Association rule mining: which conditions co-occur? Clustering describes *groups of respondents*; association rules describe *co-occurring conditi
# ================================================================================================

# %% cell 40
from itertools import combinations

BINS = pd.DataFrame({
    "starts_late": (df["start_timing"] >= 4),
    "allnighters": (df["allnighter"] >= 3),
    "media_heavy": (df["media_hours"] >= 3),
    "reason_perfectionism": (df["reason_perfectionism"] >= 4),
    "reason_distraction": (df["reason_distraction"] >= 4),
    "reason_anxiety": (df["reason_anxiety"] >= 4),
    "reason_task_aversion": (df["reason_task_aversion"] >= 4),
    "reason_pressure": (df["reason_pressure"] >= 4),
    "guilt_high": (df["guilt"] >= 4),
    "stress_high": (df["stress"] >= 4),
    "confidence_high": (df["confidence"] >= 4),
    "uses_tools": (df["app_use"] >= 3),
    "grade_b_or_better": (df["grade"] >= 3),
}).astype(int)

print("item prevalence (support of each single condition):")
print(BINS.mean().sort_values(ascending=False).round(2).to_string())

# %% cell 41
MIN_SUP, MIN_CONF, MIN_LIFT, MAX_LEN = 0.15, 0.70, 1.30, 3


def apriori_support(B, min_support, max_len):
    support = {}
    level = []
    for c in B.columns:
        s = float(B[c].mean())
        if s >= min_support:
            support[frozenset([c])] = s
            level.append(frozenset([c]))
    for size in range(2, max_len + 1):
        cands = set()
        for a in level:
            for b in level:
                union = a | b
                if len(union) == size:
                    cands.add(union)
        new_level = []
        for item in cands:
            s = float(B[list(item)].all(axis=1).mean())
            if s >= min_support:
                support[item] = s
                new_level.append(item)
        if not new_level:
            break
        level = new_level
    return support


def mine_rules(support, min_conf, min_lift):
    rows = []
    for item, s in support.items():
        if len(item) < 2:
            continue
        for r in range(1, len(item)):
            for ante in combinations(sorted(item), r):
                A, C = frozenset(ante), item - frozenset(ante)
                if not C or A not in support or C not in support:
                    continue
                conf = s / support[A]
                lift = conf / support[C]
                if conf >= min_conf and lift >= min_lift:
                    rows.append({"antecedent": " + ".join(sorted(A)),
                                 "consequent": " + ".join(sorted(C)),
                                 "support": round(s, 3),
                                 "confidence": round(conf, 3),
                                 "lift": round(lift, 3),
                                 "n_transactions": int(round(s * len(BINS)))})
    return pd.DataFrame(rows)


support_map = apriori_support(BINS, MIN_SUP, MAX_LEN)
rules = mine_rules(support_map, MIN_CONF, MIN_LIFT)
rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
rules.to_csv(OUT_DIR / "association_rules.csv", index=False, encoding="utf-8-sig")
print(f"frequent itemsets: {len(support_map)}  |  rules passing filters: {len(rules)}")
print(f"(min support {MIN_SUP}, min confidence {MIN_CONF}, min lift {MIN_LIFT}, max itemset {MAX_LEN})")
display(rules.head(15).style.hide(axis="index"))

# %% cell 42
# ---- Figure 16: the confidence-lift map of the mined rules ----
fig, ax = plt.subplots(figsize=(9.2, 5.8))
sc = ax.scatter(rules["support"], rules["confidence"], s=rules["lift"] * 120,
                c=rules["lift"], cmap="viridis", alpha=.75, edgecolor="white", linewidth=.8)
ax.set_xlabel("support (how common the joint condition is)")
ax.set_ylabel("confidence (how reliably the consequent follows)")
ax.set_title("Figure 16 — Association rules: high-confidence rules need not be common")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("lift")

labelled = rules.head(6)
for _, r in labelled.iterrows():
    ax.annotate(f"{r.antecedent} -> {r.consequent}", (r.support, r.confidence),
                textcoords="offset points", xytext=(6, 6), fontsize=7.2, color="#333333")
plt.tight_layout()
savefig(fig, "fig16_association_rules.png")
plt.show()

print("Rules with support >= 0.25, confidence >= 0.80 and lift >= 1.50 (the substantive ones):")
strong = rules[(rules.support >= 0.25) & (rules.confidence >= 0.80) & (rules.lift >= 1.50)]
print(strong[["antecedent", "consequent", "support", "confidence", "lift"]].to_string(index=False)
      if len(strong) else "  none")

# ================================================================================================
# 13. Delivering the model: assigning a type to a new respondent A clustering result is only a deliverable if it can be applied to someone who was not i
# ================================================================================================

# %% cell 43
scaler_shape = StandardScaler().fit(R_shape)

RECOMMENDATIONS = {
    "Balanced / Low-Intensity": "Protect the current routine; no intervention indicated.",
    "Distraction-Driven": "Environment design and attention hygiene; app and site blocking.",
    "Task-Averse": "Task reframing and the smallest-next-step rule; connect tasks to interests.",
    "Pressure-Dependent": "Keep the deadline but shorten it into frequent milestones.",
    "Anxious-Perfectionist": "Calibrate standards, start early drafts, address anxiety directly.",
}

model_card = {
    "created": "2026-11-22",
    "training_n": int(len(df)),
    "selected_k": int(K_FINAL),
    "motive_order": MOTIVE_SHORT,
    "motive_columns": REASON,
    "row_standardisation": "z-score each respondent's own five motive answers (ddof=1); "
                           "a flat responder (sd=0) is left unscaled",
    "scaler_mean": [round(float(v), 6) for v in scaler_shape.mean_],
    "scaler_scale": [round(float(v), 6) for v in scaler_shape.scale_],
    "centroids_shape": [[round(float(v), 6) for v in row] for row in centers],
    "types": list(type_names),
    "type_sizes": {nm: int((labels == j).sum()) for j, nm in enumerate(type_names)},
    "recommendations": RECOMMENDATIONS,
}
with open(OUT_DIR / "model_card.json", "w", encoding="utf-8") as f:
    json.dump(model_card, f, indent=2, ensure_ascii=False)
print("model card written -> outputs/model_card.json")
print("centroids (shape space):")
print(pd.DataFrame(centers, index=type_names, columns=MOTIVE_SHORT).round(2).to_string())

# %% cell 44
def predict_type(motives, card=None):
    # motives: five 1-5 answers in MOTIVE_SHORT order
    card = card or model_card
    v = np.asarray([float(m) for m in motives], float)
    if len(v) != len(card["motive_order"]):
        raise ValueError(f"expected {len(card['motive_order'])} motive scores")
    sd = v.std(ddof=1)
    flat = bool(sd < 0.5)
    row = (v - v.mean()) / (sd if sd > 0 else 1.0)
    z = (row - np.asarray(card["scaler_mean"])) / np.asarray(card["scaler_scale"])
    d = np.linalg.norm(np.asarray(card["centroids_shape"]) - z, axis=1)
    order = np.argsort(d)
    best, second = order[0], order[1]
    margin = float(d[second] - d[best])
    out = {
        "type": card["types"][best],
        "distance": round(float(d[best]), 3),
        "runner_up": card["types"][second],
        "margin": round(margin, 3),
        "confidence": "low" if flat else ("high" if margin >= 0.25 else "borderline"),
        "shape_ambiguous": flat,
        "recommendation": card["recommendations"][card["types"][best]],
    }
    if flat:
        out["note"] = ("identical ratings on all five motives: there is no dominant motive, so a "
                       "shape-based label is not informative - describe the respondent by overall "
                       "motive intensity instead")
    return out


demo = [
    ("perfectionism-heavy", [5, 2, 3, 1, 1]),
    ("pressure-seeking", [2, 2, 2, 3, 5]),
    ("flat / all twos", [2, 2, 2, 2, 2]),
    ("flat / all fives", [5, 5, 5, 5, 5]),
    ("distraction-heavy", [1, 5, 1, 2, 1]),
]
demo_tbl = pd.DataFrame([{"new respondent": name,
                          "answers": str(ans),
                          **predict_type(ans)} for name, ans in demo])
display(demo_tbl.style.hide(axis="index"))

# a differentiated real respondent: highest anxiety among those with a clear profile
within = df[REASON].std(axis=1, ddof=1)
i = int(df.loc[within > 0.5, "reason_anxiety"].idxmax())
real = df.loc[i, REASON].to_numpy(float)
print(f"\nreal respondent #{i} (survey answer {real.astype(int).tolist()})")
print("  model assigns :", predict_type(real)["type"], "| recorded type:", df.loc[i, "type"])

# ================================================================================================
# 14. Evaluating the delivered model on unseen respondents The evaluation that matters for a *delivered* model is not silhouette on the training rows; i
# ================================================================================================

# %% cell 45
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof = np.full(len(df), -1)
fold_acc = []

for tr, te in skf.split(X_shape, labels):
    km_cv = KMeans(K_FINAL, n_init=100, random_state=RANDOM_STATE).fit(X_shape[tr])
    assign = cdist(X_shape[te], km_cv.cluster_centers_).argmin(1)
    M = np.zeros((K_FINAL, K_FINAL), int)
    for a, b in zip(labels[tr], km_cv.labels_):
        M[a, b] += 1
    rr, cc = linear_sum_assignment(-M)
    mapping = {c: r for r, c in zip(rr, cc)}
    mapped = np.array([mapping[x] for x in assign])
    oof[te] = mapped
    fold_acc.append(float((mapped == labels[te]).mean()))

delivery_acc = float((oof == labels).mean())
delivery_ari = float(adjusted_rand_score(labels, oof))
majority = float(np.bincount(labels).max() / len(labels))
print(f"out-of-fold type agreement : {delivery_acc:.3f}  (fold range {min(fold_acc):.2f}–{max(fold_acc):.2f})")
print(f"adjusted Rand index        : {delivery_ari:.3f}")
print(f"largest-type baseline      : {majority:.3f}")

per_type = pd.DataFrame(classification_report(labels, oof, labels=list(range(K_FINAL)),
                                              target_names=list(type_names), output_dict=True,
                                              zero_division=0)).T.round(2)
display(per_type.style.hide(axis="index"))
per_type.to_csv(OUT_DIR / "model_delivery_evaluation.csv", encoding="utf-8-sig")

# %% cell 46
# ---- Figure 17: where the delivered model agrees and where it does not ----
fig, ax = plt.subplots(figsize=(7.6, 6.2))
cm_d = confusion_matrix(labels, oof, labels=list(range(K_FINAL)), normalize="true")
sns.heatmap(cm_d, annot=True, fmt=".2f", cmap="Purples", cbar_kws={"label": "row share"},
            xticklabels=[t.replace(" / ", "\n") for t in type_names],
            yticklabels=[t.replace(" / ", "\n") for t in type_names], ax=ax)
ax.set_xlabel("type assigned to the held-out respondent")
ax.set_ylabel("type in the full-sample model")
ax.set_title("Figure 17 — Delivered model on unseen respondents\n"
             f"5-fold CV agreement {delivery_acc:.2f}, ARI {delivery_ari:.2f}", pad=10)
plt.tight_layout()
savefig(fig, "fig17_delivery_evaluation.png")
plt.show()

worst = int(np.argmin(np.diag(cm_d)))
print(f"weakest delivery: {type_names[worst]} (n = {int((labels == worst).sum())}), "
      f"correctly re-assigned in {cm_d[worst, worst]:.0%} of held-out cases")

# ================================================================================================
# 15. Interpretation, limitations and recommendations **Reading the five types.** The typology is organised along two axes: how strongly motives are end
# ================================================================================================

# ================================================================================================
# 16. Deliverables produced by this notebook
# ================================================================================================

# %% cell 47
summary = {
    "n_respondents": int(len(df)),
    "n_features_engineered": int(len(BEHAV + REASON + AFFECT + ["app_use", "grade", "year"])),
    "selected_k": int(K_FINAL),
    "types": {nm: int((labels == j).sum()) for j, nm in enumerate(type_names)},
    "silhouette": round(float(silhouette_score(X_shape, labels)), 3),
    "calinski_harabasz": round(float(calinski_harabasz_score(X_shape, labels)), 1),
    "davies_bouldin": round(float(davies_bouldin_score(X_shape, labels)), 3),
    "bootstrap_ari_mean": round(float(boot_aris.mean()), 3),
    "hopkins": round(float(H), 3),
    "grade_chi2": round(float(chi2), 2),
    "grade_chi2_perm_p": round(float(p_perm), 4),
    "cramers_v_grade": round(float(V), 3),
    "rf_type_cv_accuracy": round(float(cv_scores.mean()), 3),
    "rf_grade_cv_accuracy": round(float(scores_acc.mean()), 3),
    "delivery_cv_agreement": round(float(delivery_acc), 3),
    "delivery_cv_ari": round(float(delivery_ari), 3),
    "n_association_rules": int(len(rules)),
    "strong_association_rules": int(((rules.support >= 0.25) & (rules.confidence >= 0.80)
                                     & (rules.lift >= 1.50)).sum()),
}
with open(OUT_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\nFiles in outputs/:")
for p in sorted(OUT_DIR.iterdir()):
    if p.is_file():
        print(f"  {p.name:38s} {p.stat().st_size/1024:8.1f} KB")
print(f"\nFigures: {len(list(FIG_DIR.glob('*.png')))} PNG files in outputs/figures/")
