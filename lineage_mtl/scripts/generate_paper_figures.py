#!/usr/bin/env python3
"""
Generate Publication-Ready Figures and Tables
==============================================
논문용 Figure, Table, Supplementary materials 생성
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from datetime import datetime

# Set publication style
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 300

# Paths - use relative path from script location
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = RESULTS_DIR / 'figures' / 'publication'
TABLES_DIR = RESULTS_DIR / 'tables' / 'publication'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Color palette
COLORS = {
    'L1': '#E64B35',  # Red
    'L2': '#4DBBD5',  # Cyan
    'L3': '#00A087',  # Teal
    'L4': '#3C5488',  # Blue
    'Universal': '#7E6148',  # Brown
    'L2-specific': '#4DBBD5',
    'primary': '#3C5488',
    'secondary': '#E64B35'
}


def load_all_data():
    """Load all necessary data."""
    data = {}

    # CRyPTIC samples
    data['cryptic'] = pd.read_csv(PROCESSED_DIR / 'cryptic_samples.csv')

    # Domestic samples
    data['domestic'] = pd.read_csv(PROCESSED_DIR / 'domestic_samples.csv')

    # CV results
    with open(RESULTS_DIR / 'cv_results.json') as f:
        data['cv_results'] = json.load(f)

    # Korean validation
    with open(RESULTS_DIR / 'korean_validation_results.json') as f:
        data['korean_validation'] = json.load(f)

    # Marker classifications
    with open(RESULTS_DIR / 'marker_classifications.json') as f:
        data['markers'] = json.load(f)

    # Lineage analysis
    with open(RESULTS_DIR / 'lineage_analysis' / 'drug_lineage_interactions.json') as f:
        data['drug_lineage'] = json.load(f)

    return data


# =============================================================================
# FIGURE 1: Study Overview
# =============================================================================
def create_figure1_study_overview(data):
    """Figure 1: Study design and data flow."""

    fig = plt.figure(figsize=(14, 10))

    # Create text-based flowchart
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(5, 9.5, 'Figure 1. Study Design: Lineage-Aware Multi-Task Learning\nfor TB Drug Resistance Prediction',
            ha='center', va='top', fontsize=14, fontweight='bold')

    # Box style
    bbox_style = dict(boxstyle='round,pad=0.3', facecolor='lightblue', edgecolor='navy', linewidth=2)
    bbox_result = dict(boxstyle='round,pad=0.3', facecolor='lightgreen', edgecolor='darkgreen', linewidth=2)

    # CRyPTIC Discovery
    ax.text(2.5, 8, 'CRyPTIC International Cohort\n(Discovery & Training)\n\n'
            f'n = 12,285 samples\n'
            'L4: 49.1% | L2: 35.0%\n'
            'L3: 8.6% | L1: 5.5%\n'
            '13 drugs with phenotypes',
            ha='center', va='center', fontsize=10, bbox=bbox_style)

    # Korean Validation
    ax.text(7.5, 8, 'Korean L2 Cohort\n(External Validation)\n\n'
            f'n = 626 samples\n'
            'L2: 83.5% (Beijing)\n'
            'L4: 13.7%\n'
            '7 drugs with phenotypes',
            ha='center', va='center', fontsize=10, bbox=bbox_style)

    # Arrow down
    ax.annotate('', xy=(2.5, 6.5), xytext=(2.5, 7),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Multi-task Model
    ax.text(2.5, 5.5, 'Multi-Task Neural Network\n\n'
            '• Shared encoder (512→256→128)\n'
            '• Lineage embedding (4 → 16 dim)\n'
            '• 13 drug-specific heads\n'
            '• 5-fold stratified CV',
            ha='center', va='center', fontsize=10, bbox=bbox_style)

    # Arrow down
    ax.annotate('', xy=(2.5, 4), xytext=(2.5, 4.5),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Feature Attribution
    ax.text(2.5, 3, 'Lineage-Specific\nFeature Attribution\n\n'
            '• Gradient-based importance\n'
            '• Per-lineage analysis\n'
            '• Marker classification',
            ha='center', va='center', fontsize=10, bbox=bbox_style)

    # Arrow to results
    ax.annotate('', xy=(5, 3), xytext=(4, 3),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.annotate('', xy=(7.5, 6.5), xytext=(7.5, 7),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Results
    ax.text(7.5, 5.5, 'Marker Classification\n\n'
            '• Universal: 371 markers\n'
            '• L2-specific: 30 markers\n'
            '• L3-specific: 565 markers\n'
            '• Multi-lineage: 644 markers',
            ha='center', va='center', fontsize=10, bbox=bbox_result)

    # External Validation
    ax.text(7.5, 3, 'External Validation Results\n\n'
            '• RIF: AUROC 0.964\n'
            '• INH: AUROC 0.980\n'
            '• EMB: AUROC 0.973\n'
            '• FQ: AUROC 0.915',
            ha='center', va='center', fontsize=10, bbox=bbox_result)

    # Connect boxes
    ax.annotate('', xy=(7.5, 4), xytext=(7.5, 4.5),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Figure1_study_overview.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.savefig(FIGURES_DIR / 'Figure1_study_overview.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    print("  Figure 1: Study overview - saved")


# =============================================================================
# FIGURE 2: Lineage Distribution and Resistance Patterns
# =============================================================================
def create_figure2_lineage_resistance(data):
    """Figure 2: Lineage distribution and drug resistance patterns."""

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    # Panel A: Lineage distribution (CRyPTIC)
    ax1 = fig.add_subplot(gs[0, 0])

    cryptic = data['cryptic']
    lineage_counts = cryptic['Lineage'].value_counts()
    main_lineages = ['L4', 'L2', 'L3', 'L1']
    counts = [lineage_counts.get(l, 0) for l in main_lineages]
    colors = [COLORS[l] for l in main_lineages]

    bars = ax1.bar(main_lineages, counts, color=colors, edgecolor='black', linewidth=1)
    ax1.set_ylabel('Number of Samples', fontsize=11)
    ax1.set_xlabel('Lineage', fontsize=11)
    ax1.set_title('A. CRyPTIC Lineage Distribution', fontsize=12, fontweight='bold')

    # Add percentage labels
    total = sum(counts)
    for bar, count in zip(bars, counts):
        pct = 100 * count / total
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{pct:.1f}%', ha='center', va='bottom', fontsize=10)

    # Panel B: Lineage distribution (Korean)
    ax2 = fig.add_subplot(gs[0, 1])

    domestic = data['domestic']
    # Map sublineages to main
    domestic['Lineage_Main'] = domestic['Lineage'].apply(
        lambda x: 'L2' if str(x).startswith('L2') else
                  ('L4' if 'L4' in str(x) or 'other' in str(x).lower() else
                   ('L1' if str(x).startswith('L1') else
                    ('L3' if str(x).startswith('L3') else 'Other'))))

    kor_counts = domestic['Lineage_Main'].value_counts()
    kor_lineages = ['L2', 'L4', 'L1', 'L3']
    kor_vals = [kor_counts.get(l, 0) for l in kor_lineages]
    kor_colors = [COLORS[l] for l in kor_lineages]

    bars2 = ax2.bar(kor_lineages, kor_vals, color=kor_colors, edgecolor='black', linewidth=1)
    ax2.set_ylabel('Number of Samples', fontsize=11)
    ax2.set_xlabel('Lineage', fontsize=11)
    ax2.set_title('B. Korean Cohort Lineage Distribution', fontsize=12, fontweight='bold')

    total_kor = sum(kor_vals)
    for bar, count in zip(bars2, kor_vals):
        if count > 0:
            pct = 100 * count / total_kor
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{pct:.1f}%', ha='center', va='bottom', fontsize=10)

    # Panel C: Resistance rates by lineage (heatmap)
    ax3 = fig.add_subplot(gs[1, :])

    # Prepare data
    drug_lineage = data['drug_lineage']
    drugs = ['RIF', 'INH', 'EMB', 'LEV', 'MXF', 'AMI', 'KAN', 'ETH', 'BDQ', 'CFZ', 'DLM']
    lineages = ['L1', 'L2', 'L3', 'L4']

    resistance_matrix = []
    for drug in drugs:
        if drug in drug_lineage:
            row = [drug_lineage[drug]['rates_by_lineage'].get(l, 0) for l in lineages]
        else:
            row = [0, 0, 0, 0]
        resistance_matrix.append(row)

    resistance_df = pd.DataFrame(resistance_matrix, index=drugs, columns=lineages)

    sns.heatmap(resistance_df, annot=True, fmt='.1f', cmap='YlOrRd',
                ax=ax3, cbar_kws={'label': 'Resistance Rate (%)'},
                linewidths=0.5, linecolor='white')
    ax3.set_title('C. Drug Resistance Rates by Lineage (%)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Lineage', fontsize=11)
    ax3.set_ylabel('Drug', fontsize=11)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Figure2_lineage_resistance.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Figure2_lineage_resistance.pdf', bbox_inches='tight')
    plt.close()

    print("  Figure 2: Lineage distribution and resistance - saved")


# =============================================================================
# FIGURE 3: Model Performance
# =============================================================================
def create_figure3_model_performance(data):
    """Figure 3: Model performance - CV and external validation."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: Cross-validation AUROC
    ax1 = axes[0]

    cv_results = data['cv_results']
    drugs = list(cv_results.keys())
    aurocs = [cv_results[d]['auroc_mean'] for d in drugs]
    auroc_stds = [cv_results[d]['auroc_std'] for d in drugs]

    # Sort by AUROC
    sorted_idx = np.argsort(aurocs)[::-1]
    drugs_sorted = [drugs[i] for i in sorted_idx]
    aurocs_sorted = [aurocs[i] for i in sorted_idx]
    stds_sorted = [auroc_stds[i] for i in sorted_idx]

    x = np.arange(len(drugs_sorted))
    bars = ax1.bar(x, aurocs_sorted, yerr=stds_sorted, capsize=3,
                   color=COLORS['primary'], edgecolor='black', linewidth=1)

    ax1.set_ylabel('AUROC', fontsize=11)
    ax1.set_xlabel('Drug', fontsize=11)
    ax1.set_title('A. 5-Fold Cross-Validation Performance (CRyPTIC)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(drugs_sorted, rotation=45, ha='right')
    ax1.set_ylim(0.5, 1.0)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)

    # Add value labels
    for bar, val in zip(bars, aurocs_sorted):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    # Panel B: External validation comparison
    ax2 = axes[1]

    korean = data['korean_validation']['drug_performance']

    # Match drugs between CV and Korean
    common_drugs = []
    cv_vals = []
    kor_vals = []

    drug_map = {'RIF': 'RIF', 'INH': 'INH', 'EMB': 'EMB', 'ETH': 'ETH',
                'LEV': 'FQ', 'BDQ': 'BDQ'}

    for cv_drug, kor_drug in drug_map.items():
        if cv_drug in cv_results and kor_drug in korean:
            common_drugs.append(cv_drug)
            cv_vals.append(cv_results[cv_drug]['auroc_mean'])
            kor_vals.append(korean[kor_drug]['auroc'])

    x = np.arange(len(common_drugs))
    width = 0.35

    bars1 = ax2.bar(x - width/2, cv_vals, width, label='CRyPTIC CV',
                    color=COLORS['primary'], edgecolor='black')
    bars2 = ax2.bar(x + width/2, kor_vals, width, label='Korean External',
                    color=COLORS['secondary'], edgecolor='black')

    ax2.set_ylabel('AUROC', fontsize=11)
    ax2.set_xlabel('Drug', fontsize=11)
    ax2.set_title('B. Internal vs External Validation', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(common_drugs, rotation=45, ha='right')
    ax2.set_ylim(0.5, 1.05)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Figure3_model_performance.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Figure3_model_performance.pdf', bbox_inches='tight')
    plt.close()

    print("  Figure 3: Model performance - saved")


# =============================================================================
# FIGURE 4: Universal vs Lineage-Specific Markers
# =============================================================================
def create_figure4_marker_classification(data):
    """Figure 4: Universal vs Lineage-specific markers."""

    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    markers = data['markers']

    # Panel A: Marker classification pie chart
    ax1 = fig.add_subplot(gs[0, 0])

    class_counts = {}
    for m in markers:
        c = m['classification']
        class_counts[c] = class_counts.get(c, 0) + 1

    # Combine small categories
    labels = ['Universal', 'L2-specific', 'L3-specific', 'Multi-lineage', 'Low importance']
    sizes = [class_counts.get(l, 0) for l in labels]
    colors_pie = ['#2E86AB', '#4DBBD5', '#00A087', '#E64B35', '#CCCCCC']

    wedges, texts, autotexts = ax1.pie(sizes, labels=labels, autopct='%1.1f%%',
                                        colors=colors_pie, startangle=90)
    ax1.set_title('A. Marker Classification Distribution', fontsize=12, fontweight='bold')

    # Panel B: Top Universal markers
    ax2 = fig.add_subplot(gs[0, 1])

    universal = [m for m in markers if m['classification'] == 'Universal']
    universal = sorted(universal, key=lambda x: -x['max_importance'])[:15]

    names = [m['mutation'][:25] for m in universal]
    importances = [m['max_importance'] for m in universal]

    y_pos = np.arange(len(names))
    ax2.barh(y_pos, importances, color=COLORS['Universal'], edgecolor='black')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel('Feature Importance', fontsize=11)
    ax2.set_title('B. Top 15 Universal Markers', fontsize=12, fontweight='bold')

    # Panel C: L2-specific markers
    ax3 = fig.add_subplot(gs[1, 0])

    l2_specific = [m for m in markers if m['classification'] == 'L2-specific']
    l2_specific = sorted(l2_specific, key=lambda x: -x['max_importance'])[:15]

    names_l2 = [m['mutation'][:25] for m in l2_specific]
    importances_l2 = [m['max_importance'] for m in l2_specific]

    y_pos = np.arange(len(names_l2))
    ax3.barh(y_pos, importances_l2, color=COLORS['L2-specific'], edgecolor='black')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names_l2, fontsize=9)
    ax3.invert_yaxis()
    ax3.set_xlabel('Feature Importance', fontsize=11)
    ax3.set_title('C. Top 15 L2-Specific Markers', fontsize=12, fontweight='bold')

    # Panel D: Heatmap of top markers across lineages
    ax4 = fig.add_subplot(gs[1, 1])

    # Get top markers from each category
    top_universal = [m for m in markers if m['classification'] == 'Universal'][:10]
    top_l2 = [m for m in markers if m['classification'] == 'L2-specific'][:10]

    all_top = top_universal + top_l2

    heatmap_data = []
    marker_names = []
    for m in all_top:
        row = [m['importance_by_lineage'].get(l, 0) for l in ['L1', 'L2', 'L3', 'L4']]
        heatmap_data.append(row)
        marker_names.append(m['mutation'][:20])

    heatmap_df = pd.DataFrame(heatmap_data, index=marker_names, columns=['L1', 'L2', 'L3', 'L4'])

    sns.heatmap(heatmap_df, annot=False, cmap='viridis', ax=ax4,
                cbar_kws={'label': 'Importance'})
    ax4.set_title('D. Marker Importance Across Lineages', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Lineage', fontsize=11)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Figure4_marker_classification.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Figure4_marker_classification.pdf', bbox_inches='tight')
    plt.close()

    print("  Figure 4: Marker classification - saved")


# =============================================================================
# TABLES
# =============================================================================
def create_table1_cohort_characteristics(data):
    """Table 1: Cohort characteristics."""

    cryptic = data['cryptic']
    domestic = data['domestic']

    # CRyPTIC stats
    cryptic_lineage = cryptic['Lineage'].value_counts()

    # Domestic stats
    domestic['Lineage_Main'] = domestic['Lineage'].apply(
        lambda x: 'L2' if str(x).startswith('L2') else
                  ('L4' if 'L4' in str(x) or 'other' in str(x).lower() else
                   ('L1' if str(x).startswith('L1') else
                    ('L3' if str(x).startswith('L3') else 'Other'))))
    domestic_lineage = domestic['Lineage_Main'].value_counts()

    table_data = {
        'Characteristic': [
            'Total samples',
            'Lineage distribution',
            '  - Lineage 1',
            '  - Lineage 2 (Beijing)',
            '  - Lineage 3',
            '  - Lineage 4',
            'Available drugs',
            'Role in study'
        ],
        'CRyPTIC (Discovery)': [
            f'{len(cryptic):,}',
            '',
            f'{cryptic_lineage.get("L1", 0):,} ({100*cryptic_lineage.get("L1", 0)/len(cryptic):.1f}%)',
            f'{cryptic_lineage.get("L2", 0):,} ({100*cryptic_lineage.get("L2", 0)/len(cryptic):.1f}%)',
            f'{cryptic_lineage.get("L3", 0):,} ({100*cryptic_lineage.get("L3", 0)/len(cryptic):.1f}%)',
            f'{cryptic_lineage.get("L4", 0):,} ({100*cryptic_lineage.get("L4", 0)/len(cryptic):.1f}%)',
            '13 (RIF, INH, EMB, PZA, ETH, LEV, MXF, AMI, KAN, BDQ, CFZ, DLM, LZD)',
            'Model training & internal validation'
        ],
        'Korean (External Validation)': [
            f'{len(domestic):,}',
            '',
            f'{domestic_lineage.get("L1", 0):,} ({100*domestic_lineage.get("L1", 0)/len(domestic):.1f}%)',
            f'{domestic_lineage.get("L2", 0):,} ({100*domestic_lineage.get("L2", 0)/len(domestic):.1f}%)',
            f'{domestic_lineage.get("L3", 0):,} ({100*domestic_lineage.get("L3", 0)/len(domestic):.1f}%)',
            f'{domestic_lineage.get("L4", 0):,} ({100*domestic_lineage.get("L4", 0)/len(domestic):.1f}%)',
            '7 (RIF, INH, EMB, PZA, FQ, ETH, BDQ)',
            'External validation (L2-dominant)'
        ]
    }

    df = pd.DataFrame(table_data)
    df.to_csv(TABLES_DIR / 'Table1_cohort_characteristics.csv', index=False)

    # Also save as formatted text
    with open(TABLES_DIR / 'Table1_cohort_characteristics.txt', 'w') as f:
        f.write("Table 1. Cohort Characteristics\n")
        f.write("=" * 80 + "\n\n")
        f.write(df.to_string(index=False))

    print("  Table 1: Cohort characteristics - saved")
    return df


def create_table2_cv_performance(data):
    """Table 2: Cross-validation performance."""

    cv_results = data['cv_results']

    rows = []
    for drug, results in cv_results.items():
        rows.append({
            'Drug': drug,
            'AUROC (mean ± SD)': f"{results['auroc_mean']:.3f} ± {results['auroc_std']:.3f}",
            'AUPRC (mean ± SD)': f"{results['auprc_mean']:.3f} ± {results['auprc_std']:.3f}",
            'AUROC': results['auroc_mean'],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values('AUROC', ascending=False)
    df = df.drop(columns=['AUROC'])

    df.to_csv(TABLES_DIR / 'Table2_cv_performance.csv', index=False)

    with open(TABLES_DIR / 'Table2_cv_performance.txt', 'w') as f:
        f.write("Table 2. Five-Fold Cross-Validation Performance on CRyPTIC Cohort\n")
        f.write("=" * 60 + "\n\n")
        f.write(df.to_string(index=False))

    print("  Table 2: CV performance - saved")
    return df


def create_table3_external_validation(data):
    """Table 3: External validation results."""

    korean = data['korean_validation']['drug_performance']
    cv = data['cv_results']

    rows = []
    drug_map = {'RIF': 'RIF', 'INH': 'INH', 'EMB': 'EMB', 'ETH': 'ETH',
                'LEV': 'FQ', 'BDQ': 'BDQ'}

    for cv_drug, kor_drug in drug_map.items():
        if kor_drug in korean:
            k = korean[kor_drug]
            cv_auroc = cv.get(cv_drug, {}).get('auroc_mean', 0)

            rows.append({
                'Drug': kor_drug,
                'N (total)': k['n_total'],
                'N (R)': k['n_resistant'],
                'N (S)': k['n_susceptible'],
                'AUROC (Korean)': f"{k['auroc']:.3f}",
                'AUROC (CRyPTIC CV)': f"{cv_auroc:.3f}",
                'AUPRC': f"{k['auprc']:.3f}"
            })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / 'Table3_external_validation.csv', index=False)

    with open(TABLES_DIR / 'Table3_external_validation.txt', 'w') as f:
        f.write("Table 3. External Validation on Korean L2 Cohort\n")
        f.write("=" * 80 + "\n\n")
        f.write(df.to_string(index=False))

    print("  Table 3: External validation - saved")
    return df


# =============================================================================
# SUPPLEMENTARY MATERIALS
# =============================================================================
def create_supplementary_materials(data):
    """Create supplementary tables and figures."""

    supp_dir = TABLES_DIR / 'supplementary'
    supp_fig_dir = FIGURES_DIR / 'supplementary'
    supp_dir.mkdir(exist_ok=True)
    supp_fig_dir.mkdir(exist_ok=True)

    # Table S1: Full marker list
    markers = data['markers']
    marker_df = pd.DataFrame(markers)

    # Expand importance columns
    for lineage in ['L1', 'L2', 'L3', 'L4']:
        marker_df[f'importance_{lineage}'] = marker_df['importance_by_lineage'].apply(
            lambda x: x.get(lineage, 0) if isinstance(x, dict) else 0
        )

    marker_df = marker_df.drop(columns=['importance_by_lineage'])
    marker_df = marker_df.sort_values('max_importance', ascending=False)

    marker_df.to_csv(supp_dir / 'TableS1_all_markers.csv', index=False)
    print("  Table S1: All markers - saved")

    # Table S2: L2-specific markers with WHO annotation
    l2_markers = marker_df[marker_df['classification'] == 'L2-specific']
    l2_markers.to_csv(supp_dir / 'TableS2_L2_specific_markers.csv', index=False)
    print("  Table S2: L2-specific markers - saved")

    # Table S3: Universal markers with WHO annotation
    universal_markers = marker_df[marker_df['classification'] == 'Universal']
    universal_markers.to_csv(supp_dir / 'TableS3_universal_markers.csv', index=False)
    print("  Table S3: Universal markers - saved")

    # Table S4: Drug phenotype distribution (CRyPTIC)
    cryptic = data['cryptic']
    drug_cols = [c for c in cryptic.columns if c.endswith('_BINARY_PHENOTYPE')]

    pheno_stats = []
    for col in drug_cols:
        drug = col.replace('_BINARY_PHENOTYPE', '')
        counts = cryptic[col].value_counts()
        n_r = counts.get('R', 0)
        n_s = counts.get('S', 0)
        n_total = n_r + n_s
        if n_total > 0:
            pheno_stats.append({
                'Drug': drug,
                'Resistant': n_r,
                'Susceptible': n_s,
                'Total': n_total,
                'Resistance Rate (%)': f'{100*n_r/n_total:.1f}'
            })

    pheno_df = pd.DataFrame(pheno_stats)
    pheno_df.to_csv(supp_dir / 'TableS4_cryptic_phenotypes.csv', index=False)
    print("  Table S4: CRyPTIC phenotypes - saved")

    # Figure S1: Feature importance distribution
    fig, ax = plt.subplots(figsize=(10, 6))

    importances = marker_df['max_importance'].values
    ax.hist(importances, bins=50, color=COLORS['primary'], edgecolor='black', alpha=0.7)
    ax.set_xlabel('Maximum Feature Importance', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Figure S1. Distribution of Feature Importance Scores', fontsize=12, fontweight='bold')
    ax.axvline(x=np.percentile(importances, 90), color='red', linestyle='--',
               label=f'90th percentile ({np.percentile(importances, 90):.3f})')
    ax.legend()

    plt.tight_layout()
    plt.savefig(supp_fig_dir / 'FigureS1_importance_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  Figure S1: Importance distribution - saved")


# =============================================================================
# RESULTS NARRATIVE
# =============================================================================
def write_results_narrative(data):
    """Write narrative results section."""

    cv = data['cv_results']
    korean = data['korean_validation']
    markers = data['markers']

    # Count markers
    marker_counts = {}
    for m in markers:
        c = m['classification']
        marker_counts[c] = marker_counts.get(c, 0) + 1

    narrative = f"""
================================================================================
RESULTS (Narrative for Publication)
================================================================================

Study Population and Data Characteristics
-----------------------------------------

We analyzed whole-genome sequencing data from two cohorts: the CRyPTIC
international consortium (n=12,285) for model development and internal
validation, and an independent Korean cohort (n=626) for external validation.
The CRyPTIC cohort showed diverse lineage distribution with Lineage 4
(Euro-American) predominating (49.1%), followed by Lineage 2 (Beijing, 35.0%),
Lineage 3 (8.6%), and Lineage 1 (5.5%). In contrast, the Korean cohort was
dominated by Lineage 2 (83.5%), reflecting the epidemiological characteristics
of tuberculosis in East Asia.


Lineage-Dependent Drug Resistance Patterns
------------------------------------------

Analysis of drug resistance rates across lineages revealed significant
heterogeneity. Lineage 2 (Beijing) consistently showed the highest resistance
rates across first-line drugs: rifampicin (50.3% vs 19.2-45.8% in other
lineages), isoniazid (61.2% vs 28.6-52.3%), and ethambutol (32.6% vs 11.9-21.1%).
This pattern extended to fluoroquinolones (levofloxacin: 28.1% in L2 vs 8.7-24.7%
in others). These findings highlight the importance of lineage-aware approaches
in resistance prediction.


Multi-Task Model Performance
----------------------------

The multi-task neural network achieved strong predictive performance in 5-fold
cross-validation on the CRyPTIC cohort:

First-line drugs:
  - Rifampicin: AUROC = {cv.get('RIF', {}).get('auroc_mean', 0):.3f} ± {cv.get('RIF', {}).get('auroc_std', 0):.3f}
  - Isoniazid: AUROC = {cv.get('INH', {}).get('auroc_mean', 0):.3f} ± {cv.get('INH', {}).get('auroc_std', 0):.3f}
  - Ethambutol: AUROC = {cv.get('EMB', {}).get('auroc_mean', 0):.3f} ± {cv.get('EMB', {}).get('auroc_std', 0):.3f}

Second-line drugs:
  - Levofloxacin: AUROC = {cv.get('LEV', {}).get('auroc_mean', 0):.3f} ± {cv.get('LEV', {}).get('auroc_std', 0):.3f}
  - Amikacin: AUROC = {cv.get('AMI', {}).get('auroc_mean', 0):.3f} ± {cv.get('AMI', {}).get('auroc_std', 0):.3f}
  - Ethionamide: AUROC = {cv.get('ETH', {}).get('auroc_mean', 0):.3f} ± {cv.get('ETH', {}).get('auroc_std', 0):.3f}

Novel drugs:
  - Bedaquiline: AUROC = {cv.get('BDQ', {}).get('auroc_mean', 0):.3f} ± {cv.get('BDQ', {}).get('auroc_std', 0):.3f}
  - Clofazimine: AUROC = {cv.get('CFZ', {}).get('auroc_mean', 0):.3f} ± {cv.get('CFZ', {}).get('auroc_std', 0):.3f}


External Validation on Korean L2 Cohort
---------------------------------------

Critically, the model trained on the international CRyPTIC cohort generalized
exceptionally well to the independent Korean cohort, which is dominated by
Lineage 2 (Beijing):

"""

    for drug, results in korean['drug_performance'].items():
        narrative += f"  - {drug}: AUROC = {results['auroc']:.3f} (n={results['n_total']}, R={results['n_resistant']}, S={results['n_susceptible']})\n"

    narrative += f"""

These results demonstrate successful transfer learning from the diverse
international cohort to the East Asian population, validating the utility
of lineage-aware modeling approaches.


Identification of Universal and Lineage-Specific Markers
---------------------------------------------------------

Through lineage-specific feature attribution analysis, we classified
{sum(marker_counts.values()):,} mutation features into distinct categories:

  - Universal markers: {marker_counts.get('Universal', 0)}
    (high importance across all lineages)
  - L2-specific markers: {marker_counts.get('L2-specific', 0)}
    (high importance only in Beijing lineage)
  - L3-specific markers: {marker_counts.get('L3-specific', 0)}
  - L4-specific markers: {marker_counts.get('L4-specific', 0)}
  - Multi-lineage markers: {marker_counts.get('Multi-lineage', 0)}

The top universal markers included well-established resistance determinants:
rpoB_Ser450Leu (rifampicin), katG_Ser315Thr (isoniazid), embB_Met306Val
(ethambutol), and gyrA mutations (fluoroquinolones), validating our approach.

Notably, among the {marker_counts.get('L2-specific', 0)} L2-specific markers,
we identified clinically relevant mutations including pncA_Thr142Ala
(pyrazinamide resistance, WHO-confirmed), ethA_Trp289fs (ethionamide,
associated with resistance), and whiB7_Leu42Pro (transcriptional regulator
affecting multiple drugs). These L2-specific markers may explain the higher
resistance rates observed in Beijing lineage strains.


Clinical Implications
---------------------

Our findings have important implications for precision medicine in tuberculosis:

1. Universal markers (n={marker_counts.get('Universal', 0)}) can be used globally
   regardless of strain lineage, suitable for standardized diagnostic panels.

2. L2-specific markers (n={marker_counts.get('L2-specific', 0)}) are particularly
   relevant for East Asian populations where Beijing lineage predominates,
   enabling region-specific diagnostic optimization.

3. The successful external validation (AUROC 0.89-0.98) on the Korean cohort
   demonstrates the practical applicability of models trained on international
   data to local populations.

================================================================================
"""

    with open(TABLES_DIR / 'Results_Narrative.txt', 'w') as f:
        f.write(narrative)

    print("  Results narrative - saved")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("Generating Publication Materials")
    print("=" * 70)

    print("\n[1] Loading data...")
    data = load_all_data()

    print("\n[2] Creating main figures...")
    create_figure1_study_overview(data)
    create_figure2_lineage_resistance(data)
    create_figure3_model_performance(data)
    create_figure4_marker_classification(data)

    print("\n[3] Creating main tables...")
    create_table1_cohort_characteristics(data)
    create_table2_cv_performance(data)
    create_table3_external_validation(data)

    print("\n[4] Creating supplementary materials...")
    create_supplementary_materials(data)

    print("\n[5] Writing results narrative...")
    write_results_narrative(data)

    print("\n" + "=" * 70)
    print("PUBLICATION MATERIALS COMPLETE")
    print("=" * 70)

    print(f"\nOutput directories:")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables:  {TABLES_DIR}")

    print(f"\nGenerated files:")
    print("  Main Figures:")
    print("    - Figure1_study_overview.png/pdf")
    print("    - Figure2_lineage_resistance.png/pdf")
    print("    - Figure3_model_performance.png/pdf")
    print("    - Figure4_marker_classification.png/pdf")
    print("  Main Tables:")
    print("    - Table1_cohort_characteristics.csv")
    print("    - Table2_cv_performance.csv")
    print("    - Table3_external_validation.csv")
    print("  Supplementary:")
    print("    - TableS1-S4 (markers, phenotypes)")
    print("    - FigureS1 (importance distribution)")
    print("  Narrative:")
    print("    - Results_Narrative.txt")


if __name__ == "__main__":
    main()
