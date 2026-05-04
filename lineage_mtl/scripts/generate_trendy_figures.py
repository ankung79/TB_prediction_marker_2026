#!/usr/bin/env python3
"""
Generate Trendy Publication-Ready Figures
==========================================
Modern, minimalist style with individual figure files
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from datetime import datetime

# =============================================================================
# MODERN STYLE CONFIGURATION
# =============================================================================

# Use DejaVu Sans (available on most systems)
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': False,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

# Modern color palettes
PALETTE = {
    # Vibrant gradient colors
    'primary': '#6366F1',      # Indigo
    'secondary': '#EC4899',    # Pink
    'accent': '#14B8A6',       # Teal
    'warning': '#F59E0B',      # Amber
    'success': '#10B981',      # Emerald
    'danger': '#EF4444',       # Red

    # Lineage colors (modern gradient feel)
    'L1': '#F472B6',           # Pink
    'L2': '#60A5FA',           # Blue
    'L3': '#34D399',           # Green
    'L4': '#A78BFA',           # Purple

    # Neutrals
    'dark': '#1F2937',
    'medium': '#6B7280',
    'light': '#E5E7EB',
    'bg': '#F9FAFB',

    # Gradient stops
    'grad_start': '#6366F1',
    'grad_end': '#EC4899',
}

# Custom colormaps
def create_custom_cmap():
    colors = ['#F9FAFB', '#C7D2FE', '#818CF8', '#6366F1', '#4F46E5', '#3730A3']
    return LinearSegmentedColormap.from_list('custom_purple', colors)

CUSTOM_CMAP = create_custom_cmap()

# Paths - use relative path from script location
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures' / 'publication' / 'trendy'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_all_data():
    """Load all necessary data."""
    data = {}
    data['cryptic'] = pd.read_csv(PROCESSED_DIR / 'cryptic_samples.csv')
    data['domestic'] = pd.read_csv(PROCESSED_DIR / 'domestic_samples.csv')

    with open(RESULTS_DIR / 'cv_results.json') as f:
        data['cv_results'] = json.load(f)
    with open(RESULTS_DIR / 'korean_validation_results.json') as f:
        data['korean_validation'] = json.load(f)
    with open(RESULTS_DIR / 'marker_classifications.json') as f:
        data['markers'] = json.load(f)
    with open(RESULTS_DIR / 'lineage_analysis' / 'drug_lineage_interactions.json') as f:
        data['drug_lineage'] = json.load(f)

    return data


def add_rounded_bar(ax, x, height, width=0.6, color='#6366F1', alpha=1.0, radius=0.1):
    """Add a bar with rounded top corners."""
    from matplotlib.patches import FancyBboxPatch
    bar = FancyBboxPatch(
        (x - width/2, 0), width, height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=color, edgecolor='none', alpha=alpha
    )
    ax.add_patch(bar)
    return bar


# =============================================================================
# FIGURE 1A: CRyPTIC Lineage Distribution (Donut Chart)
# =============================================================================
def create_fig1a_cryptic_lineage(data):
    """Modern donut chart for CRyPTIC lineage distribution."""

    fig, ax = plt.subplots(figsize=(8, 8))

    cryptic = data['cryptic']
    lineage_counts = cryptic['Lineage'].value_counts()

    lineages = ['L4', 'L2', 'L3', 'L1']
    counts = [lineage_counts.get(l, 0) for l in lineages]
    colors = [PALETTE[l] for l in lineages]
    total = sum(counts)

    # Create donut
    wedges, texts, autotexts = ax.pie(
        counts, labels=None, autopct='',
        colors=colors, startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=3),
        pctdistance=0.75
    )

    # Add center text
    ax.text(0, 0, f'{total:,}\nsamples', ha='center', va='center',
            fontsize=24, fontweight='bold', color=PALETTE['dark'])

    # Custom legend with percentages
    legend_labels = [f'{l}: {c:,} ({100*c/total:.1f}%)' for l, c in zip(lineages, counts)]
    ax.legend(wedges, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.1),
              ncol=2, frameon=False, fontsize=11)

    ax.set_title('CRyPTIC Cohort\nLineage Distribution', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig1A_cryptic_lineage.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig1A_cryptic_lineage.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 1A: CRyPTIC lineage donut - saved")


# =============================================================================
# FIGURE 1B: Korean Cohort Lineage Distribution
# =============================================================================
def create_fig1b_korean_lineage(data):
    """Modern donut chart for Korean lineage distribution."""

    fig, ax = plt.subplots(figsize=(8, 8))

    domestic = data['domestic']
    domestic['Lineage_Main'] = domestic['Lineage'].apply(
        lambda x: 'L2' if str(x).startswith('L2') else
                  ('L4' if 'L4' in str(x) or 'other' in str(x).lower() else
                   ('L1' if str(x).startswith('L1') else
                    ('L3' if str(x).startswith('L3') else 'Other'))))

    lineage_counts = domestic['Lineage_Main'].value_counts()
    lineages = ['L2', 'L4', 'L1', 'L3']
    counts = [lineage_counts.get(l, 0) for l in lineages]
    colors = [PALETTE[l] for l in lineages]
    total = sum(counts)

    # Create donut
    wedges, texts, autotexts = ax.pie(
        counts, labels=None, autopct='',
        colors=colors, startangle=90,
        wedgeprops=dict(width=0.5, edgecolor='white', linewidth=3),
        pctdistance=0.75
    )

    # Add center text
    ax.text(0, 0, f'{total:,}\nsamples', ha='center', va='center',
            fontsize=24, fontweight='bold', color=PALETTE['dark'])

    # Highlight L2 dominance
    ax.text(0, -0.2, 'L2 Dominant', ha='center', va='center',
            fontsize=12, color=PALETTE['L2'], fontweight='bold')

    legend_labels = [f'{l}: {c:,} ({100*c/total:.1f}%)' for l, c in zip(lineages, counts)]
    ax.legend(wedges, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.1),
              ncol=2, frameon=False, fontsize=11)

    ax.set_title('Korean Cohort\nLineage Distribution', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig1B_korean_lineage.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig1B_korean_lineage.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 1B: Korean lineage donut - saved")


# =============================================================================
# FIGURE 2: Drug Resistance Heatmap (Modern Style)
# =============================================================================
def create_fig2_resistance_heatmap(data):
    """Modern heatmap for drug resistance rates."""

    fig, ax = plt.subplots(figsize=(10, 8))

    drug_lineage = data['drug_lineage']
    drugs = ['RIF', 'INH', 'EMB', 'LEV', 'MXF', 'AMI', 'KAN', 'ETH', 'BDQ', 'CFZ', 'DLM']
    lineages = ['L1', 'L2', 'L3', 'L4']

    # Build matrix
    matrix = []
    for drug in drugs:
        if drug in drug_lineage:
            row = [drug_lineage[drug]['rates_by_lineage'].get(l, 0) for l in lineages]
        else:
            row = [0, 0, 0, 0]
        matrix.append(row)

    df = pd.DataFrame(matrix, index=drugs, columns=lineages)

    # Create custom diverging colormap
    cmap = LinearSegmentedColormap.from_list('resistance',
        ['#F0FDF4', '#86EFAC', '#22C55E', '#FBBF24', '#F97316', '#EF4444'])

    # Plot heatmap
    sns.heatmap(df, annot=True, fmt='.1f', cmap=cmap,
                ax=ax, cbar_kws={'label': 'Resistance Rate (%)', 'shrink': 0.8},
                linewidths=2, linecolor='white',
                annot_kws={'size': 11, 'weight': 'bold'},
                vmin=0, vmax=70)

    # Style adjustments
    ax.set_title('Drug Resistance Rates by Lineage', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)
    ax.set_xlabel('Lineage', fontsize=13, fontweight='bold')
    ax.set_ylabel('Drug', fontsize=13, fontweight='bold')

    # Color lineage labels
    for i, label in enumerate(ax.get_xticklabels()):
        label.set_color(PALETTE[lineages[i]])
        label.set_fontweight('bold')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig2_resistance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig2_resistance_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 2: Resistance heatmap - saved")


# =============================================================================
# FIGURE 3A: CV Performance (Lollipop Chart)
# =============================================================================
def create_fig3a_cv_performance(data):
    """Modern lollipop chart for CV performance."""

    fig, ax = plt.subplots(figsize=(10, 8))

    cv_results = data['cv_results']
    drugs = list(cv_results.keys())
    aurocs = [cv_results[d]['auroc_mean'] for d in drugs]
    stds = [cv_results[d]['auroc_std'] for d in drugs]

    # Sort by AUROC
    sorted_idx = np.argsort(aurocs)[::-1]
    drugs_sorted = [drugs[i] for i in sorted_idx]
    aurocs_sorted = [aurocs[i] for i in sorted_idx]
    stds_sorted = [stds[i] for i in sorted_idx]

    y_pos = np.arange(len(drugs_sorted))

    # Color based on performance
    colors = []
    for a in aurocs_sorted:
        if a >= 0.9:
            colors.append(PALETTE['success'])
        elif a >= 0.8:
            colors.append(PALETTE['primary'])
        elif a >= 0.7:
            colors.append(PALETTE['warning'])
        else:
            colors.append(PALETTE['danger'])

    # Draw lollipop stems
    for i, (y, auroc) in enumerate(zip(y_pos, aurocs_sorted)):
        ax.plot([0.5, auroc], [y, y], color=colors[i], linewidth=2, alpha=0.7)

    # Draw lollipop heads
    ax.scatter(aurocs_sorted, y_pos, s=200, c=colors, zorder=5, edgecolors='white', linewidth=2)

    # Error bars
    ax.errorbar(aurocs_sorted, y_pos, xerr=stds_sorted, fmt='none',
                ecolor='gray', capsize=3, alpha=0.5)

    # Add value labels
    for i, (auroc, y) in enumerate(zip(aurocs_sorted, y_pos)):
        ax.text(auroc + 0.02, y, f'{auroc:.3f}', va='center', fontsize=10, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(drugs_sorted, fontsize=11)
    ax.set_xlim(0.5, 1.05)
    ax.set_xlabel('AUROC', fontsize=13, fontweight='bold')
    ax.axvline(x=0.9, color=PALETTE['success'], linestyle='--', alpha=0.3, label='Excellent (≥0.9)')
    ax.axvline(x=0.8, color=PALETTE['primary'], linestyle='--', alpha=0.3, label='Good (≥0.8)')

    ax.set_title('5-Fold Cross-Validation Performance', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)
    ax.legend(loc='lower right', frameon=False)

    # Remove top/right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig3A_cv_performance.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig3A_cv_performance.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 3A: CV performance lollipop - saved")


# =============================================================================
# FIGURE 3B: External Validation Comparison (Dumbbell Chart)
# =============================================================================
def create_fig3b_external_validation(data):
    """Dumbbell chart comparing CV vs External validation."""

    fig, ax = plt.subplots(figsize=(10, 6))

    cv = data['cv_results']
    korean = data['korean_validation']['drug_performance']

    # Drug mapping
    drug_map = {'RIF': 'RIF', 'INH': 'INH', 'EMB': 'EMB', 'ETH': 'ETH', 'LEV': 'FQ', 'BDQ': 'BDQ'}

    drugs = []
    cv_vals = []
    kor_vals = []

    for cv_drug, kor_drug in drug_map.items():
        if cv_drug in cv and kor_drug in korean:
            drugs.append(cv_drug if cv_drug != 'LEV' else 'FQ')
            cv_vals.append(cv[cv_drug]['auroc_mean'])
            kor_vals.append(korean[kor_drug]['auroc'])

    y_pos = np.arange(len(drugs))

    # Draw connecting lines
    for i, (cv_v, kor_v) in enumerate(zip(cv_vals, kor_vals)):
        ax.plot([cv_v, kor_v], [i, i], color=PALETTE['light'], linewidth=4, zorder=1)

    # Draw points
    ax.scatter(cv_vals, y_pos, s=150, c=PALETTE['primary'], label='CRyPTIC CV',
               zorder=5, edgecolors='white', linewidth=2)
    ax.scatter(kor_vals, y_pos, s=150, c=PALETTE['secondary'], label='Korean External',
               zorder=5, edgecolors='white', linewidth=2)

    # Add value labels
    for i, (cv_v, kor_v) in enumerate(zip(cv_vals, kor_vals)):
        offset = 0.015
        ax.text(cv_v - offset, i, f'{cv_v:.2f}', va='center', ha='right', fontsize=9,
                color=PALETTE['primary'], fontweight='bold')
        ax.text(kor_v + offset, i, f'{kor_v:.2f}', va='center', ha='left', fontsize=9,
                color=PALETTE['secondary'], fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(drugs, fontsize=12, fontweight='bold')
    ax.set_xlim(0.7, 1.05)
    ax.set_xlabel('AUROC', fontsize=13, fontweight='bold')

    ax.set_title('Internal vs External Validation', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)
    ax.legend(loc='lower right', frameon=False, fontsize=11)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig3B_external_validation.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig3B_external_validation.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 3B: External validation dumbbell - saved")


# =============================================================================
# FIGURE 4A: Marker Classification (Modern Pie/Sunburst)
# =============================================================================
def create_fig4a_marker_classification(data):
    """Modern pie chart for marker classification."""

    fig, ax = plt.subplots(figsize=(10, 10))

    markers = data['markers']

    class_counts = {}
    for m in markers:
        c = m['classification']
        class_counts[c] = class_counts.get(c, 0) + 1

    # Order by importance
    categories = ['Universal', 'L2-specific', 'L3-specific', 'Multi-lineage', 'L4-specific', 'Low importance']
    counts = [class_counts.get(c, 0) for c in categories if class_counts.get(c, 0) > 0]
    labels = [c for c in categories if class_counts.get(c, 0) > 0]

    # Modern colors
    colors = ['#6366F1', '#60A5FA', '#34D399', '#F59E0B', '#A78BFA', '#E5E7EB'][:len(counts)]

    # Explode universal and L2-specific
    explode = [0.05 if l in ['Universal', 'L2-specific'] else 0 for l in labels]

    wedges, texts, autotexts = ax.pie(
        counts, labels=None, autopct='',
        colors=colors, startangle=90, explode=explode,
        wedgeprops=dict(width=0.6, edgecolor='white', linewidth=3),
        pctdistance=0.75
    )

    # Add center statistics
    total = sum(counts)
    ax.text(0, 0.1, f'{total:,}', ha='center', va='center',
            fontsize=32, fontweight='bold', color=PALETTE['dark'])
    ax.text(0, -0.15, 'markers', ha='center', va='center',
            fontsize=14, color=PALETTE['medium'])

    # Custom legend
    legend_labels = [f'{l}: {c:,} ({100*c/total:.1f}%)' for l, c in zip(labels, counts)]
    ax.legend(wedges, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.15),
              ncol=2, frameon=False, fontsize=11)

    ax.set_title('Marker Classification', fontsize=18, fontweight='bold',
                 color=PALETTE['dark'], pad=20)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig4A_marker_classification.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig4A_marker_classification.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 4A: Marker classification pie - saved")


# =============================================================================
# FIGURE 4B: Top Universal Markers (Horizontal Bar)
# =============================================================================
def create_fig4b_universal_markers(data):
    """Modern horizontal bar chart for universal markers."""

    fig, ax = plt.subplots(figsize=(10, 8))

    markers = data['markers']
    universal = [m for m in markers if m['classification'] == 'Universal']
    universal = sorted(universal, key=lambda x: -x['max_importance'])[:15]

    names = [m['mutation'][:30] for m in universal]
    importances = [m['max_importance'] for m in universal]

    y_pos = np.arange(len(names))

    # Gradient effect using alpha
    for i, (name, imp) in enumerate(zip(names, importances)):
        alpha = 0.5 + 0.5 * (imp / max(importances))
        ax.barh(i, imp, color=PALETTE['primary'], alpha=alpha,
                edgecolor='white', linewidth=1, height=0.7)

    # Add value labels
    for i, imp in enumerate(importances):
        ax.text(imp + 0.001, i, f'{imp:.3f}', va='center', fontsize=9, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance', fontsize=13, fontweight='bold')

    ax.set_title('Top 15 Universal Markers', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig4B_universal_markers.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig4B_universal_markers.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 4B: Universal markers bar - saved")


# =============================================================================
# FIGURE 4C: L2-Specific Markers
# =============================================================================
def create_fig4c_l2_markers(data):
    """Modern horizontal bar chart for L2-specific markers."""

    fig, ax = plt.subplots(figsize=(10, 8))

    markers = data['markers']
    l2_specific = [m for m in markers if m['classification'] == 'L2-specific']
    l2_specific = sorted(l2_specific, key=lambda x: -x['max_importance'])[:15]

    names = [m['mutation'][:30] for m in l2_specific]
    importances = [m['max_importance'] for m in l2_specific]

    y_pos = np.arange(len(names))

    # Gradient effect
    for i, (name, imp) in enumerate(zip(names, importances)):
        alpha = 0.5 + 0.5 * (imp / max(importances)) if importances else 0.5
        ax.barh(i, imp, color=PALETTE['L2'], alpha=alpha,
                edgecolor='white', linewidth=1, height=0.7)

    # Add value labels
    for i, imp in enumerate(importances):
        ax.text(imp + 0.0005, i, f'{imp:.4f}', va='center', fontsize=9, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Feature Importance', fontsize=13, fontweight='bold')

    ax.set_title('Top 15 L2-Specific Markers\n(Beijing Lineage)', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig4C_l2_specific_markers.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig4C_l2_specific_markers.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 4C: L2-specific markers bar - saved")


# =============================================================================
# FIGURE 4D: Marker Importance Heatmap by Lineage
# =============================================================================
def create_fig4d_marker_heatmap(data):
    """Heatmap of marker importance across lineages."""

    fig, ax = plt.subplots(figsize=(8, 12))

    markers = data['markers']

    # Get top markers from each category
    universal = [m for m in markers if m['classification'] == 'Universal'][:10]
    l2_specific = [m for m in markers if m['classification'] == 'L2-specific'][:10]

    all_top = universal + l2_specific

    heatmap_data = []
    marker_names = []
    marker_types = []

    for m in all_top:
        row = [m['importance_by_lineage'].get(l, 0) for l in ['L1', 'L2', 'L3', 'L4']]
        heatmap_data.append(row)
        marker_names.append(m['mutation'][:25])
        marker_types.append('Universal' if m in universal else 'L2-specific')

    df = pd.DataFrame(heatmap_data, index=marker_names, columns=['L1', 'L2', 'L3', 'L4'])

    # Custom colormap
    cmap = LinearSegmentedColormap.from_list('importance',
        ['#F9FAFB', '#DDD6FE', '#A78BFA', '#7C3AED', '#5B21B6'])

    sns.heatmap(df, annot=True, fmt='.3f', cmap=cmap, ax=ax,
                cbar_kws={'label': 'Importance', 'shrink': 0.5},
                linewidths=2, linecolor='white',
                annot_kws={'size': 9})

    # Color y-labels by type
    for i, label in enumerate(ax.get_yticklabels()):
        if marker_types[i] == 'Universal':
            label.set_color(PALETTE['primary'])
        else:
            label.set_color(PALETTE['L2'])
        label.set_fontweight('bold')

    # Color x-labels by lineage
    for i, label in enumerate(ax.get_xticklabels()):
        lineage = ['L1', 'L2', 'L3', 'L4'][i]
        label.set_color(PALETTE[lineage])
        label.set_fontweight('bold')
        label.set_fontsize(12)

    ax.set_title('Marker Importance\nAcross Lineages', fontsize=16, fontweight='bold',
                 color=PALETTE['dark'], pad=20)
    ax.set_xlabel('')
    ax.set_ylabel('')

    # Add type annotations
    ax.axhline(y=10, color='white', linewidth=4)
    ax.text(-1.8, 5, 'Universal', rotation=90, va='center', ha='center',
            fontsize=11, fontweight='bold', color=PALETTE['primary'])
    ax.text(-1.8, 15, 'L2-specific', rotation=90, va='center', ha='center',
            fontsize=11, fontweight='bold', color=PALETTE['L2'])

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig4D_marker_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig4D_marker_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 4D: Marker heatmap - saved")


# =============================================================================
# FIGURE 5: Study Flow Diagram (Modern Style)
# =============================================================================
def create_fig5_study_flow(data):
    """Modern study flow diagram."""

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    def draw_box(ax, x, y, w, h, text, color, text_color='white'):
        box = FancyBboxPatch((x, y), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.3",
                             facecolor=color, edgecolor='none',
                             alpha=0.9)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=11, color=text_color, fontweight='bold',
                linespacing=1.5)

    def draw_arrow(ax, x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=PALETTE['medium'],
                                    lw=2, connectionstyle='arc3,rad=0'))

    # Title
    ax.text(7, 9.5, 'Lineage-Aware Drug Resistance Prediction', ha='center',
            fontsize=18, fontweight='bold', color=PALETTE['dark'])
    ax.text(7, 9.0, 'Multi-Task Learning Framework', ha='center',
            fontsize=14, color=PALETTE['medium'])

    # Data sources
    draw_box(ax, 0.5, 6.5, 4, 2,
             'CRyPTIC Cohort\n━━━━━━━━━━\n12,285 samples\nL4: 49% | L2: 35%\n13 drugs',
             PALETTE['primary'])

    draw_box(ax, 9.5, 6.5, 4, 2,
             'Korean Cohort\n━━━━━━━━━━\n626 samples\nL2: 84% (Beijing)\n7 drugs',
             PALETTE['secondary'])

    # Arrows
    draw_arrow(ax, 2.5, 6.5, 2.5, 5.5)
    draw_arrow(ax, 11.5, 6.5, 11.5, 5.5)

    # Processing
    draw_box(ax, 0.5, 3.5, 4, 2,
             'Multi-Task NN\n━━━━━━━━━━\nShared Encoder\nLineage Embedding\n13 Drug Heads',
             PALETTE['L3'])

    draw_box(ax, 9.5, 3.5, 4, 2,
             'External Validation\n━━━━━━━━━━\nTransfer Learning\nL2 Performance',
             PALETTE['L3'])

    # Arrows
    draw_arrow(ax, 2.5, 3.5, 2.5, 2.5)
    draw_arrow(ax, 4.5, 4.5, 9.5, 4.5)
    draw_arrow(ax, 11.5, 3.5, 11.5, 2.5)

    # Results
    draw_box(ax, 0.5, 0.5, 4, 2,
             'Marker Classification\n━━━━━━━━━━\n371 Universal\n30 L2-specific\n644 Multi-lineage',
             PALETTE['primary'], 'white')

    draw_box(ax, 9.5, 0.5, 4, 2,
             'Validation Results\n━━━━━━━━━━\nAUROC 0.89-0.98\nSuccessful Transfer\nto Korean L2',
             PALETTE['secondary'], 'white')

    # Central connection
    draw_box(ax, 5.5, 1.5, 3, 1,
             'Clinical Impact',
             PALETTE['accent'], 'white')

    draw_arrow(ax, 4.5, 1.5, 5.5, 2)
    draw_arrow(ax, 9.5, 1.5, 8.5, 2)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig5_study_flow.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig5_study_flow.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 5: Study flow diagram - saved")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("Generating Trendy Publication Figures")
    print("=" * 70)

    print("\n[1] Loading data...")
    data = load_all_data()

    print("\n[2] Creating individual figures...")

    # Figure 1: Lineage distributions
    create_fig1a_cryptic_lineage(data)
    create_fig1b_korean_lineage(data)

    # Figure 2: Resistance patterns
    create_fig2_resistance_heatmap(data)

    # Figure 3: Model performance
    create_fig3a_cv_performance(data)
    create_fig3b_external_validation(data)

    # Figure 4: Marker analysis
    create_fig4a_marker_classification(data)
    create_fig4b_universal_markers(data)
    create_fig4c_l2_markers(data)
    create_fig4d_marker_heatmap(data)

    # Figure 5: Study overview
    create_fig5_study_flow(data)

    print("\n" + "=" * 70)
    print("TRENDY FIGURES COMPLETE")
    print("=" * 70)

    print(f"\nOutput directory: {FIGURES_DIR}")
    print("\nGenerated files:")
    print("  - Fig1A_cryptic_lineage.png/pdf")
    print("  - Fig1B_korean_lineage.png/pdf")
    print("  - Fig2_resistance_heatmap.png/pdf")
    print("  - Fig3A_cv_performance.png/pdf")
    print("  - Fig3B_external_validation.png/pdf")
    print("  - Fig4A_marker_classification.png/pdf")
    print("  - Fig4B_universal_markers.png/pdf")
    print("  - Fig4C_l2_specific_markers.png/pdf")
    print("  - Fig4D_marker_heatmap.png/pdf")
    print("  - Fig5_study_flow.png/pdf")


if __name__ == "__main__":
    main()
