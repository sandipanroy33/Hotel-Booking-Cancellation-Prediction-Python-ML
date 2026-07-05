"""
eda_utils.py
-------------
Reusable EDA plotting utilities used throughout the hotel booking
cancellation analysis notebook:
- histogram_boxplot: combined boxplot + histogram for a numerical feature
- labeled_barplot: countplot with count/percentage labels
- stacked_barplot: crosstab + 100%-stacked bar chart of predictor vs target
- distribution_plot_wrt_target: distribution/boxplots split by target

Usage (import into a notebook or another script):
    from scripts.eda_utils import histogram_boxplot, labeled_barplot, ...
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def histogram_boxplot(data, feature, figsize=(10, 7), kde=False, bins=None):
    """Boxplot and histogram combined for a numerical feature."""
    f2, (ax_box2, ax_hist2) = plt.subplots(
        nrows=2,
        sharex=True,
        gridspec_kw={"height_ratios": (0.25, 0.75)},
        figsize=figsize,
    )
    sns.boxplot(data=data, x=feature, ax=ax_box2, showmeans=True, color="violet")
    if bins:
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist2, bins=bins)
    else:
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist2)
    ax_hist2.axvline(data[feature].mean(), color="green", linestyle="--")
    ax_hist2.axvline(data[feature].median(), color="black", linestyle="-")
    plt.show()


def labeled_barplot(data, feature, perc=False, n=None):
    """Barplot with count or percentage labels on top of each bar."""
    total = len(data[feature])
    count = data[feature].nunique()
    plt.figure(figsize=((count if n is None else n) + 2, 6))
    plt.xticks(rotation=90, fontsize=10)
    ax = sns.countplot(
        data=data, x=feature, palette="Paired",
        order=data[feature].value_counts().index[:n],
    )
    for p in ax.patches:
        label = "{:.1f}%".format(100 * p.get_height() / total) if perc else p.get_height()
        x = p.get_x() + p.get_width() / 2
        y = p.get_height()
        ax.annotate(
            label, (x, y), ha="center", va="center", size=12,
            xytext=(0, 5), textcoords="offset points",
        )
    plt.show()


def stacked_barplot(data, predictor, target):
    """Print category cross-tab counts and plot a 100%-stacked bar chart."""
    count = data[predictor].nunique()
    sorter = data[target].value_counts().index[-1]
    tab1 = pd.crosstab(data[predictor], data[target], margins=True).sort_values(
        by=sorter, ascending=False
    )
    print(tab1)
    print("-" * 120)
    tab = pd.crosstab(data[predictor], data[target], normalize="index").sort_values(
        by=sorter, ascending=False
    )
    tab.plot(kind="bar", stacked=True, figsize=(count + 5, 5))
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def distribution_plot_wrt_target(data, predictor, target):
    """Plot histograms/boxplots of a numerical predictor split by target class."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    target_uniq = data[target].unique()

    axs[0, 0].set_title("Distribution of target for target=" + str(target_uniq[0]))
    sns.histplot(
        data=data[data[target] == target_uniq[0]], x=predictor, kde=True,
        ax=axs[0, 0], color="teal", stat="density",
    )
    axs[0, 1].set_title("Distribution of target for target=" + str(target_uniq[1]))
    sns.histplot(
        data=data[data[target] == target_uniq[1]], x=predictor, kde=True,
        ax=axs[0, 1], color="orange", stat="density",
    )
    axs[1, 0].set_title("Boxplot w.r.t target")
    sns.boxplot(data=data, x=target, y=predictor, ax=axs[1, 0], palette="gist_rainbow")
    axs[1, 1].set_title("Boxplot (without outliers) w.r.t target")
    sns.boxplot(
        data=data, x=target, y=predictor, ax=axs[1, 1],
        showfliers=False, palette="gist_rainbow",
    )
    plt.tight_layout()
    plt.show()
