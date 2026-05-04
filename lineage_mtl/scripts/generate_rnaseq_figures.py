#!/usr/bin/env python3
"""
Generate RNA-seq Validation Figures
====================================
Figures for blood transcriptome validation of WGS-derived markers
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# Style settings
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
})

# Color palette
PALETTE = {
    'primary': '#6366F1',
    'secondary': '#EC4899',
    'success': '#10B981',
    'warning': '#F59E0B',
    'cfRNA': '#8B5CF6',
    'dual': '#EC4899',
    'mdr': '#F59E0B',
    'blood': '#3B82F6',
    'timecourse': '#10B981',
}

# Paths - use relative path from script location
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results'
VALIDATION_DIR = RESULTS_DIR / 'rnaseq_validation'
FIGURES_DIR = RESULTS_DIR / 'figures' / 'publication' / 'trendy'
SUPP_DIR = RESULTS_DIR / 'figures' / 'publication' / 'supplementary'
TABLES_DIR = RESULTS_DIR / 'tables' / 'publication'


def load_validation_data():
    """Load validation results (simulated or real)."""
    data = {}

    # Load detailed results
    results_file = VALIDATION_DIR / 'validation_results_detailed.csv'
    if results_file.exists():
        data['detailed'] = pd.read_csv(results_file)

    # Load summaries
    marker_file = VALIDATION_DIR / 'validation_marker_summary.csv'
    if marker_file.exists():
        data['marker_summary'] = pd.read_csv(marker_file)

    dataset_file = VALIDATION_DIR / 'validation_dataset_summary.csv'
    if dataset_file.exists():
        data['dataset_summary'] = pd.read_csv(dataset_file)

    # Load marker info
    marker_info_file = VALIDATION_DIR / 'markers' / 'key_markers_for_validation.csv'
    if marker_info_file.exists():
        data['marker_info'] = pd.read_csv(marker_info_file)

    return data


# =============================================================================
# Figure 6: RNA-seq Validation Overview
# =============================================================================
def create_fig6_rnaseq_validation(data):
    """Figure 6: RNA-seq validation of WGS markers in blood transcriptome."""

    fig = plt.figure(figsize=(14, 10))

    # Panel A: Detection rate by dataset (top-left)
    ax1 = fig.add_subplot(2, 2, 1)

    if 'dataset_summary' in data:
        df = data['dataset_summary']
        datasets = df['dataset'].values
        rates = df['overall_detection_rate'].values * 100

        # Shorter names
        short_names = [d.split('_')[0] for d in datasets]

        colors = [PALETTE.get(d.split('_')[1], PALETTE['primary']) if '_' in d
                  else PALETTE['primary'] for d in datasets]

        bars = ax1.barh(range(len(datasets)), rates, color=colors,
                       edgecolor='white', height=0.6)

        ax1.set_yticks(range(len(datasets)))
        ax1.set_yticklabels(short_names, fontsize=10)
        ax1.set_xlabel('Detection Rate (%)', fontsize=11)
        ax1.set_title('A. M.tb Marker Detection by Dataset', fontsize=13, fontweight='bold')

        # Add value labels
        for bar, rate in zip(bars, rates):
            ax1.text(rate + 1, bar.get_y() + bar.get_height()/2,
                    f'{rate:.1f}%', va='center', fontsize=9)

        ax1.set_xlim(0, max(rates) * 1.2)
        ax1.invert_yaxis()

    # Panel B: Detection by gene (top-right)
    ax2 = fig.add_subplot(2, 2, 2)

    if 'detailed' in data:
        df = data['detailed']
        gene_rates = df.groupby('gene')['detection_rate'].mean().sort_values(ascending=False)[:10]

        colors = [PALETTE['success'] if r > 0.2 else PALETTE['warning'] if r > 0.1
                  else PALETTE['primary'] for r in gene_rates.values]

        ax2.barh(range(len(gene_rates)), gene_rates.values * 100, color=colors,
                edgecolor='white', height=0.6)
        ax2.set_yticks(range(len(gene_rates)))
        ax2.set_yticklabels(gene_rates.index, fontsize=10)
        ax2.set_xlabel('Mean Detection Rate (%)', fontsize=11)
        ax2.set_title('B. Detection Rate by Gene', fontsize=13, fontweight='bold')
        ax2.invert_yaxis()

    # Panel C: Universal vs L2-specific detection (bottom-left)
    ax3 = fig.add_subplot(2, 2, 3)

    if 'detailed' in data:
        df = data['detailed']

        # Group by classification and dataset
        class_ds = df.groupby(['classification', 'dataset'])['detection_rate'].mean().unstack()

        if 'Universal' in class_ds.index and 'L2-specific' in class_ds.index:
            x = np.arange(len(class_ds.columns))
            width = 0.35

            universal_vals = class_ds.loc['Universal'].values * 100
            l2_vals = class_ds.loc['L2-specific'].values * 100

            ax3.bar(x - width/2, universal_vals, width, label='Universal',
                   color=PALETTE['primary'], edgecolor='white')
            ax3.bar(x + width/2, l2_vals, width, label='L2-specific',
                   color=PALETTE['secondary'], edgecolor='white')

            ax3.set_xticks(x)
            short_labels = [d.split('_')[0][:10] for d in class_ds.columns]
            ax3.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=9)
            ax3.set_ylabel('Detection Rate (%)', fontsize=11)
            ax3.set_title('C. Universal vs L2-specific Markers', fontsize=13, fontweight='bold')
            ax3.legend(loc='upper right', frameon=False)

    # Panel D: Top detected markers (bottom-right)
    ax4 = fig.add_subplot(2, 2, 4)

    if 'marker_summary' in data:
        df = data['marker_summary']
        top_markers = df.nlargest(12, 'overall_detection_rate')

        y_pos = np.arange(len(top_markers))

        # Color by classification
        colors = [PALETTE['primary'] if c == 'Universal' else PALETTE['secondary']
                 for c in top_markers['classification']]

        ax4.barh(y_pos, top_markers['overall_detection_rate'].values * 100,
                color=colors, edgecolor='white', height=0.7)

        # Truncate long mutation names
        labels = [m[:25] + '...' if len(m) > 25 else m for m in top_markers['mutation']]
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(labels, fontsize=9)
        ax4.invert_yaxis()
        ax4.set_xlabel('Overall Detection Rate (%)', fontsize=11)
        ax4.set_title('D. Top Detected Markers', fontsize=13, fontweight='bold')

        # Add coverage info
        for i, (_, row) in enumerate(top_markers.iterrows()):
            ax4.text(row['overall_detection_rate'] * 100 + 1, i,
                    f"cov:{row['mean_coverage']:.1f}", fontsize=8, va='center')

    plt.suptitle('Figure 6. Blood Transcriptome Validation of WGS-derived Markers',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'Fig6_rnaseq_validation.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGURES_DIR / 'Fig6_rnaseq_validation.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 6: RNA-seq validation - saved")


# =============================================================================
# Figure S9: Detailed Detection Heatmap
# =============================================================================
def create_figS9_detection_heatmap(data):
    """Figure S9: Detection heatmap by marker and dataset."""

    fig, ax = plt.subplots(figsize=(12, 14))

    if 'detailed' in data:
        df = data['detailed']

        # Pivot for heatmap
        pivot = df.pivot_table(index='mutation', columns='dataset',
                              values='detection_rate', aggfunc='mean')

        # Filter to top markers
        marker_means = pivot.mean(axis=1).sort_values(ascending=False)
        top_markers = marker_means.head(30).index
        pivot_top = pivot.loc[top_markers]

        # Custom colormap
        cmap = LinearSegmentedColormap.from_list('detection',
            ['#F9FAFB', '#DBEAFE', '#60A5FA', '#3B82F6', '#1D4ED8'])

        sns.heatmap(pivot_top * 100, annot=True, fmt='.0f', cmap=cmap, ax=ax,
                    cbar_kws={'label': 'Detection Rate (%)'},
                    linewidths=0.5, linecolor='white',
                    annot_kws={'size': 8})

        # Short column labels
        short_cols = [c.split('_')[0] for c in pivot_top.columns]
        ax.set_xticklabels(short_cols, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels([m[:30] for m in pivot_top.index], fontsize=9)

        ax.set_title('Figure S9. Marker Detection Across Datasets',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Dataset', fontsize=11)
        ax.set_ylabel('Marker', fontsize=11)

    plt.tight_layout()
    plt.savefig(SUPP_DIR / 'FigS9_detection_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig(SUPP_DIR / 'FigS9_detection_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig S9: Detection heatmap - saved")


# =============================================================================
# Figure S10: Coverage Distribution
# =============================================================================
def create_figS10_coverage_distribution(data):
    """Figure S10: Coverage distribution at marker positions."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if 'detailed' in data:
        df = data['detailed']

        # Panel A: Coverage by dataset
        ax1 = axes[0]
        datasets = df['dataset'].unique()

        for i, ds in enumerate(datasets):
            ds_data = df[df['dataset'] == ds]['mean_coverage']
            ds_data = ds_data[ds_data > 0]  # Only detected markers

            if len(ds_data) > 0:
                parts = ax1.violinplot([ds_data], positions=[i], widths=0.7,
                                      showmeans=True, showmedians=True)

                for pc in parts['bodies']:
                    pc.set_facecolor(list(PALETTE.values())[i % len(PALETTE)])
                    pc.set_alpha(0.7)

        ax1.set_xticks(range(len(datasets)))
        ax1.set_xticklabels([d.split('_')[0] for d in datasets], rotation=45, ha='right')
        ax1.set_ylabel('Coverage (reads)', fontsize=11)
        ax1.set_title('A. Coverage Distribution by Dataset', fontsize=12, fontweight='bold')

        # Panel B: Coverage vs Detection Rate
        ax2 = axes[1]

        # Aggregate
        agg = df.groupby('mutation').agg({
            'mean_coverage': 'mean',
            'detection_rate': 'mean',
            'classification': 'first'
        }).reset_index()

        colors = [PALETTE['primary'] if c == 'Universal' else PALETTE['secondary']
                 for c in agg['classification']]

        ax2.scatter(agg['mean_coverage'], agg['detection_rate'] * 100,
                   c=colors, alpha=0.6, edgecolors='white', s=50)

        ax2.set_xlabel('Mean Coverage', fontsize=11)
        ax2.set_ylabel('Detection Rate (%)', fontsize=11)
        ax2.set_title('B. Coverage vs Detection Rate', fontsize=12, fontweight='bold')

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=PALETTE['primary'], label='Universal'),
            Patch(facecolor=PALETTE['secondary'], label='L2-specific')
        ]
        ax2.legend(handles=legend_elements, loc='upper left', frameon=False)

    plt.suptitle('Figure S10. Read Coverage Analysis at Marker Positions',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(SUPP_DIR / 'FigS10_coverage_distribution.png', dpi=300, bbox_inches='tight')
    plt.savefig(SUPP_DIR / 'FigS10_coverage_distribution.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig S10: Coverage distribution - saved")


# =============================================================================
# Figure S11: Validation Workflow
# =============================================================================
def create_figS11_workflow(data):
    """Figure S11: RNA-seq validation workflow diagram."""

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    def draw_box(x, y, w, h, text, color, text_color='white'):
        box = FancyBboxPatch((x, y), w, h,
                             boxstyle="round,pad=0.02,rounding_size=0.3",
                             facecolor=color, edgecolor='none', alpha=0.9)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=10, color=text_color, fontweight='bold',
                linespacing=1.4)

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#6B7280',
                                    lw=2, connectionstyle='arc3,rad=0'))

    # Title
    ax.text(7, 9.5, 'Blood RNA-seq Validation Workflow', ha='center',
            fontsize=16, fontweight='bold', color='#1F2937')

    # Step 1: WGS Markers
    draw_box(0.5, 7, 3, 1.5,
             'WGS-derived Markers\n━━━━━━━━━━\n140 key markers\n(Universal + L2-specific)',
             PALETTE['primary'])

    draw_arrow(3.5, 7.75, 4.5, 7.75)

    # Step 2: Public Datasets
    draw_box(4.5, 7, 3, 1.5,
             'Public RNA-seq\n━━━━━━━━━━\n7 datasets\n(cfRNA, blood, dual)',
             PALETTE['secondary'])

    draw_arrow(7.5, 7.75, 8.5, 7.75)

    # Step 3: Download
    draw_box(8.5, 7, 3, 1.5,
             'Download FASTQ\n━━━━━━━━━━\nSRA/ENA\n~800 samples',
             '#6B7280')

    # Pipeline steps
    draw_arrow(10, 7, 10, 6)

    draw_box(8.5, 4.5, 3, 1.5,
             'Host Depletion\n━━━━━━━━━━\nAlign to hg38\nExtract unmapped',
             '#10B981')

    draw_arrow(8.5, 5.25, 7.5, 5.25)

    draw_box(4.5, 4.5, 3, 1.5,
             'M.tb Mapping\n━━━━━━━━━━\nAlign to H37Rv\nExtract M.tb reads',
             '#10B981')

    draw_arrow(4.5, 5.25, 3.5, 5.25)

    draw_box(0.5, 4.5, 3, 1.5,
             'Variant Detection\n━━━━━━━━━━\nPileup at markers\nCalculate VAF',
             '#10B981')

    # Results
    draw_arrow(2, 4.5, 2, 3.5)

    draw_box(0.5, 1.5, 4, 2,
             'Marker Detection\n━━━━━━━━━━━━━\n• Detection rate per marker\n• Coverage depth\n• VAF distribution',
             PALETTE['success'])

    draw_arrow(4.5, 2.5, 5.5, 2.5)

    draw_box(5.5, 1.5, 4, 2,
             'Clinical Correlation\n━━━━━━━━━━━━━\n• TB burden (AFB+)\n• Treatment response\n• MDR vs non-MDR',
             PALETTE['warning'])

    draw_arrow(9.5, 2.5, 10.5, 2.5)

    draw_box(10.5, 1.5, 3, 2,
             'Validation\n━━━━━━━━━━\nWGS markers\nconfirmed in\ntranscriptome',
             PALETTE['cfRNA'])

    plt.tight_layout()
    plt.savefig(SUPP_DIR / 'FigS11_rnaseq_workflow.png', dpi=300, bbox_inches='tight')
    plt.savefig(SUPP_DIR / 'FigS11_rnaseq_workflow.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig S11: Workflow diagram - saved")


# =============================================================================
# Table S5: RNA-seq Marker Detection Results
# =============================================================================
def generate_table_s5(data):
    """Generate Table S5: Marker detection across datasets."""

    if 'detailed' not in data or 'marker_info' not in data:
        print("  Table S5: Skipped (no data)")
        return

    df = data['detailed']
    marker_info = data['marker_info']

    # Create pivot table: marker x dataset detection
    pivot = df.pivot_table(
        index='mutation',
        columns='dataset',
        values='detected',
        aggfunc='first'
    ).fillna(False)

    # Add marker info
    marker_summary = df.groupby('mutation').agg({
        'gene': 'first',
        'position': 'first',
        'drug': 'first',
        'classification': 'first',
        'detection_rate': 'mean',
        'mean_coverage': 'mean'
    }).reset_index()

    # Merge with pivot
    result = marker_summary.merge(
        pivot.reset_index(),
        on='mutation',
        how='left'
    )

    # Convert boolean to Yes/No for dataset columns
    dataset_cols = [c for c in result.columns if c.startswith('PRJNA') or c.startswith('SRP')]
    for col in dataset_cols:
        result[col] = result[col].apply(lambda x: 'Yes' if x else 'No')

    # Count datasets detected
    result['datasets_detected'] = result[dataset_cols].apply(
        lambda row: sum(1 for v in row if v == 'Yes'), axis=1
    )

    # Sort by detection rate
    result = result.sort_values('detection_rate', ascending=False)

    # Rename columns
    result = result.rename(columns={
        'mutation': 'Marker',
        'gene': 'Gene',
        'position': 'Position',
        'drug': 'Drug',
        'classification': 'Classification',
        'detection_rate': 'Detection_Rate',
        'mean_coverage': 'Mean_Coverage',
        'datasets_detected': 'Datasets_Detected'
    })

    # Save
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES_DIR / 'TableS5_rnaseq_validation.csv', index=False)
    print(f"  Table S5: RNA-seq marker detection - saved ({len(result)} markers)")


# =============================================================================
# Table S6: Dataset Metadata
# =============================================================================
def generate_table_s6(data):
    """Generate Table S6: RNA-seq dataset metadata."""

    if 'dataset_summary' not in data:
        print("  Table S6: Skipped (no data)")
        return

    df = data['dataset_summary'].copy()

    # Dataset metadata (from step6 configuration)
    dataset_meta = {
        'PRJNA1073420_cfRNA': {
            'Sample_Type': 'Cell-free RNA (plasma)',
            'Description': 'cfRNA from TB patients plasma',
            'TB_Status': 'Active TB',
            'MDR_Status': 'Mixed',
            'Platform': 'Illumina NovaSeq',
            'Reference': 'Li et al. 2024'
        },
        'PRJNA413758_dual': {
            'Sample_Type': 'Dual RNA-seq',
            'Description': 'M.tb-infected macrophages',
            'TB_Status': 'In vitro',
            'MDR_Status': 'NA',
            'Platform': 'Illumina HiSeq',
            'Reference': 'Pisu et al. 2018'
        },
        'PRJNA693040_dual': {
            'Sample_Type': 'Dual RNA-seq',
            'Description': 'M.tb-infected THP-1 cells',
            'TB_Status': 'In vitro',
            'MDR_Status': 'NA',
            'Platform': 'Illumina NovaSeq',
            'Reference': 'Moreira-Teixeira et al. 2020'
        },
        'PRJNA358122_mdr': {
            'Sample_Type': 'Metatranscriptome',
            'Description': 'Sputum from MDR-TB patients',
            'TB_Status': 'Active MDR-TB',
            'MDR_Status': 'MDR',
            'Platform': 'Illumina HiSeq',
            'Reference': 'Walter et al. 2017'
        },
        'SRP003988_blood': {
            'Sample_Type': 'Blood transcriptome',
            'Description': 'Whole blood RNA-seq',
            'TB_Status': 'Active TB',
            'MDR_Status': 'Susceptible',
            'Platform': 'Illumina GA',
            'Reference': 'Berry et al. 2010'
        },
        'PRJNA550346_sputum': {
            'Sample_Type': 'Induced sputum',
            'Description': 'Sputum transcriptome',
            'TB_Status': 'Active TB',
            'MDR_Status': 'Mixed',
            'Platform': 'Illumina NovaSeq',
            'Reference': 'Singhania et al. 2019'
        },
        'PRJNA398075_sputum': {
            'Sample_Type': 'Induced sputum',
            'Description': 'Sputum metatranscriptome',
            'TB_Status': 'Active TB',
            'MDR_Status': 'Mixed',
            'Platform': 'Illumina HiSeq',
            'Reference': 'Theron et al. 2018'
        }
    }

    # Build table
    rows = []
    for _, row in df.iterrows():
        ds_id = row['dataset']
        meta = dataset_meta.get(ds_id, {})

        rows.append({
            'Dataset_ID': ds_id.split('_')[0],
            'Sample_Type': meta.get('Sample_Type', 'Unknown'),
            'Description': meta.get('Description', ''),
            'N_Samples': row.get('n_samples', 0),
            'TB_Status': meta.get('TB_Status', ''),
            'MDR_Status': meta.get('MDR_Status', ''),
            'Platform': meta.get('Platform', ''),
            'Reference': meta.get('Reference', ''),
            'Mtb_Read_Fraction': f"{row.get('mtb_read_fraction_min', 0):.3f}-{row.get('mtb_read_fraction_max', 0):.3f}",
            'Overall_Detection_Rate': f"{row['overall_detection_rate']:.3f}"
        })

    result = pd.DataFrame(rows)

    # Save
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES_DIR / 'TableS6_rnaseq_datasets.csv', index=False)
    print(f"  Table S6: Dataset metadata - saved ({len(result)} datasets)")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*70)
    print("Generating RNA-seq Validation Figures")
    print("="*70)

    # Check if validation results exist
    results_file = VALIDATION_DIR / 'validation_results_detailed.csv'
    if not results_file.exists():
        print("\n" + "="*70)
        print("ERROR: No validation results found")
        print("="*70)
        print(f"\nExpected file: {results_file}")
        print("\nPlease run the RNA-seq pipeline first:")
        print("  1. python step6_rnaseq_validation.py  # Prepare markers & pipeline")
        print("  2. Run the pipeline on your data")
        print("  3. Re-run step6 to aggregate results")
        print("  4. Then run this script to generate figures")
        return

    print("\nLoading data...")
    data = load_validation_data()

    print("\nCreating figures...")
    create_fig6_rnaseq_validation(data)
    create_figS9_detection_heatmap(data)
    create_figS10_coverage_distribution(data)
    create_figS11_workflow(data)

    print("\nGenerating supplementary tables...")
    generate_table_s5(data)
    generate_table_s6(data)

    print("\n" + "="*70)
    print("RNA-seq Validation Figures & Tables Complete")
    print("="*70)
    print(f"\nGenerated files:")
    print(f"  Figures:")
    print(f"    - Fig6_rnaseq_validation.png/pdf")
    print(f"    - FigS9_detection_heatmap.png/pdf")
    print(f"    - FigS10_coverage_distribution.png/pdf")
    print(f"    - FigS11_rnaseq_workflow.png/pdf")
    print(f"  Tables:")
    print(f"    - TableS5_rnaseq_validation.csv")
    print(f"    - TableS6_rnaseq_datasets.csv")


if __name__ == "__main__":
    main()
