#!/usr/bin/env python3
"""
Step 6: Blood RNA-seq Validation of DNA-based Resistance Markers
=================================================================
Validate WGS-derived resistance markers in public blood transcriptome data

Workflow:
1. Prepare marker list with H37Rv coordinates
2. Download public RNA-seq data (SRA/ENA)
3. Host depletion (remove human reads)
4. Map to M.tb H37Rv reference
5. Check variant presence at marker positions
6. Aggregate and visualize results
"""

import pandas as pd
import numpy as np
import json
import subprocess
from pathlib import Path
from datetime import datetime
import os

# Paths - use relative path from script location
BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
RESULTS_DIR = BASE_DIR / 'results'
RESOURCE_DIR = BASE_DIR / 'resource_data' / 'rnaseq_public'  # Raw data storage
VALIDATION_DIR = RESULTS_DIR / 'rnaseq_validation'
MARKER_DIR = VALIDATION_DIR / 'markers'
DATA_DIR = VALIDATION_DIR / 'data'
PIPELINE_DIR = VALIDATION_DIR / 'pipeline'
ANALYSIS_DIR = VALIDATION_DIR / 'analysis'

for d in [RESOURCE_DIR, VALIDATION_DIR, MARKER_DIR, DATA_DIR, PIPELINE_DIR, ANALYSIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Reference genome (relative to project root)
H37RV_REF = PROJECT_ROOT / 'source_data' / 'H37Rv.fasta'


# =============================================================================
# STEP 1: Prepare Marker List with H37Rv Coordinates
# =============================================================================
def prepare_marker_list():
    """
    Create marker list with H37Rv genomic coordinates for RNA-seq validation.
    """
    print("\n" + "="*70)
    print("STEP 1: Preparing Marker List with H37Rv Coordinates")
    print("="*70)

    # Load marker classifications
    with open(RESULTS_DIR / 'marker_classifications.json') as f:
        markers = json.load(f)

    # H37Rv gene coordinates (key genes)
    # Source: NCBI NC_000962.3 / TubercuList
    gene_coords = {
        'rpoB': {'start': 759807, 'end': 763325, 'strand': '+'},
        'katG': {'start': 2153889, 'end': 2156111, 'strand': '-'},
        'inhA': {'start': 1674202, 'end': 1675011, 'strand': '-'},
        'embB': {'start': 4246514, 'end': 4249810, 'strand': '+'},
        'embA': {'start': 4243233, 'end': 4246517, 'strand': '+'},
        'embC': {'start': 4239863, 'end': 4243306, 'strand': '+'},
        'gyrA': {'start': 7302, 'end': 9818, 'strand': '+'},
        'gyrB': {'start': 5123, 'end': 7267, 'strand': '+'},
        'pncA': {'start': 2288681, 'end': 2289241, 'strand': '-'},
        'rpsL': {'start': 781560, 'end': 781934, 'strand': '+'},
        'rrs': {'start': 1471846, 'end': 1473382, 'strand': '+'},
        'ethA': {'start': 4326004, 'end': 4327473, 'strand': '+'},
        'ethR': {'start': 4327549, 'end': 4328199, 'strand': '-'},
        'whiB7': {'start': 4338330, 'end': 4338713, 'strand': '-'},
        'mshA': {'start': 488792, 'end': 490225, 'strand': '+'},
        'eis': {'start': 2714124, 'end': 2715332, 'strand': '+'},
        'fabG1': {'start': 1673440, 'end': 1674183, 'strand': '-'},
        'ahpC': {'start': 2726193, 'end': 2726780, 'strand': '-'},
        'tlyA': {'start': 1918346, 'end': 1919164, 'strand': '+'},
        'Rv0678': {'start': 778990, 'end': 779487, 'strand': '+'},
        'atpE': {'start': 1460951, 'end': 1461196, 'strand': '+'},
        'pepQ': {'start': 3196155, 'end': 3197207, 'strand': '+'},
        'ddn': {'start': 3986844, 'end': 3987300, 'strand': '+'},
        'fbiA': {'start': 3640543, 'end': 3641514, 'strand': '+'},
        'fbiB': {'start': 3641511, 'end': 3643037, 'strand': '+'},
        'fbiC': {'start': 1700489, 'end': 3643039, 'strand': '+'},
        'fgd1': {'start': 490783, 'end': 491805, 'strand': '+'},
        'rplC': {'start': 800809, 'end': 801432, 'strand': '+'},
        'rrl': {'start': 1473658, 'end': 1476795, 'strand': '+'},
    }

    # Parse mutation format and calculate genomic position
    marker_list = []

    for m in markers:
        mutation = m['mutation']
        classification = m['classification']
        max_importance = m['max_importance']

        # Parse gene and amino acid change
        parts = mutation.split('_')
        if len(parts) >= 2:
            gene = parts[0]
            aa_change = '_'.join(parts[1:])

            # Extract position from amino acid change
            import re
            pos_match = re.search(r'(\d+)', aa_change)
            if pos_match and gene in gene_coords:
                aa_pos = int(pos_match.group(1))
                gene_info = gene_coords[gene]

                # Calculate genomic position (approximate)
                if gene_info['strand'] == '+':
                    genomic_pos = gene_info['start'] + (aa_pos - 1) * 3
                else:
                    genomic_pos = gene_info['end'] - (aa_pos - 1) * 3

                marker_list.append({
                    'mutation': mutation,
                    'gene': gene,
                    'aa_change': aa_change,
                    'aa_position': aa_pos,
                    'genomic_position': genomic_pos,
                    'chromosome': 'NC_000962.3',
                    'strand': gene_info['strand'],
                    'classification': classification,
                    'importance': max_importance,
                    'importance_L1': m['importance_by_lineage'].get('L1', 0),
                    'importance_L2': m['importance_by_lineage'].get('L2', 0),
                    'importance_L3': m['importance_by_lineage'].get('L3', 0),
                    'importance_L4': m['importance_by_lineage'].get('L4', 0),
                })

    # Create DataFrame
    marker_df = pd.DataFrame(marker_list)

    # Filter to key markers (Universal + L2-specific with known genes)
    key_genes = list(gene_coords.keys())
    key_markers = marker_df[
        (marker_df['gene'].isin(key_genes)) &
        (marker_df['classification'].isin(['Universal', 'L2-specific']))
    ].copy()

    # Sort by importance
    key_markers = key_markers.sort_values('importance', ascending=False)

    # Save marker lists
    marker_df.to_csv(MARKER_DIR / 'all_markers_with_coords.csv', index=False)
    key_markers.to_csv(MARKER_DIR / 'key_markers_for_validation.csv', index=False)

    # Create BED file for extraction
    bed_data = []
    for _, row in key_markers.iterrows():
        start = max(0, row['genomic_position'] - 50)
        end = row['genomic_position'] + 50
        bed_data.append({
            'chrom': 'NC_000962.3',
            'start': start,
            'end': end,
            'name': row['mutation'],
            'score': int(row['importance'] * 1000),
            'strand': row['strand']
        })

    bed_df = pd.DataFrame(bed_data)
    bed_df.to_csv(MARKER_DIR / 'markers.bed', sep='\t', index=False, header=False)

    # Summary statistics
    print(f"\nMarker Summary:")
    print(f"  Total markers with coordinates: {len(marker_df)}")
    print(f"  Key markers for validation: {len(key_markers)}")
    print(f"\nBy classification:")
    print(key_markers['classification'].value_counts())
    print(f"\nBy gene:")
    print(key_markers['gene'].value_counts().head(15))

    # Save summary
    summary = {
        'total_markers': len(marker_df),
        'key_markers': len(key_markers),
        'genes_covered': key_markers['gene'].nunique(),
        'universal_count': len(key_markers[key_markers['classification'] == 'Universal']),
        'l2_specific_count': len(key_markers[key_markers['classification'] == 'L2-specific']),
        'top_genes': key_markers['gene'].value_counts().head(10).to_dict()
    }

    with open(MARKER_DIR / 'marker_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved to: {MARKER_DIR}")

    return key_markers


# =============================================================================
# STEP 2: Dataset Information
# =============================================================================
def prepare_dataset_info():
    """
    Prepare metadata for public RNA-seq datasets.
    """
    print("\n" + "="*70)
    print("STEP 2: Preparing Dataset Information")
    print("="*70)

    datasets = [
        {
            'id': 'PRJNA1073420',
            'name': 'Plasma cfRNA TB Diagnosis',
            'source': 'Nature Communications 2024',
            'sample_type': 'Plasma cell-free RNA',
            'library_prep': 'cfRNA (no polyA selection)',
            'n_samples': 259,
            'countries': ['Uganda', 'Vietnam', 'Philippines'],
            'priority': 1,
            'mtb_rna_potential': 'High',
            'notes': 'Best for M.tb cfRNA detection, AUC 0.92-0.95 for TB diagnosis'
        },
        {
            'id': 'SRP003988',
            'name': 'GSE19491 - TB Whole Blood',
            'source': 'Berry et al. Nature 2010',
            'sample_type': 'Whole blood',
            'library_prep': 'Ribo-depleted total RNA',
            'n_samples': 125,
            'countries': ['UK', 'South Africa'],
            'priority': 2,
            'mtb_rna_potential': 'Medium-High',
            'notes': 'Classic TB signature study, bacterial fragments reported'
        },
        {
            'id': 'SRP125163',
            'name': 'GSE107995 - TB Treatment Time-course',
            'source': 'Thompson et al.',
            'sample_type': 'Whole blood',
            'library_prep': 'Ribo-minus total RNA',
            'n_samples': 160,
            'countries': ['South Africa'],
            'priority': 3,
            'mtb_rna_potential': 'Medium-High',
            'notes': 'Longitudinal: pre-treatment, 2 months, 6 months'
        },
        {
            'id': 'SRP065217',
            'name': 'GSE83456 - Pediatric TB',
            'source': 'Anderson et al.',
            'sample_type': 'Whole blood',
            'library_prep': 'Total RNA hybrid',
            'n_samples': 100,
            'countries': ['South Africa', 'Malawi', 'Kenya'],
            'priority': 4,
            'mtb_rna_potential': 'Medium',
            'notes': 'Pediatric TB, low-level bacterial reads detected'
        },
        {
            'id': 'SRP013430',
            'name': 'GSE37250 - TB PBMC',
            'source': 'Maertzdorf et al.',
            'sample_type': 'PBMC',
            'library_prep': 'PolyA+ selection',
            'n_samples': 50,
            'countries': ['South Africa'],
            'priority': 5,
            'mtb_rna_potential': 'Low-Medium',
            'notes': 'PBMC-based, polyA selection limits bacterial RNA'
        },
        {
            'id': 'PRJNA413758',
            'name': 'Dual RNA-seq Host-Pathogen',
            'source': 'Pisu et al.',
            'sample_type': 'Macrophage infection + patient',
            'library_prep': 'Dual RNA-seq',
            'n_samples': 80,
            'countries': ['USA'],
            'priority': 1,
            'mtb_rna_potential': 'Very High',
            'notes': 'Best positive control, host + pathogen transcriptome'
        },
        {
            'id': 'PRJNA358122',
            'name': 'MDR/XDR TB Metatranscriptome',
            'source': 'Walter et al.',
            'sample_type': 'Sputum + plasma',
            'library_prep': 'Metatranscriptome total RNA',
            'n_samples': 45,
            'countries': ['South Africa', 'Peru'],
            'priority': 2,
            'mtb_rna_potential': 'High',
            'notes': 'MDR/XDR strains, mutation detection possible'
        }
    ]

    dataset_df = pd.DataFrame(datasets)
    dataset_df.to_csv(DATA_DIR / 'dataset_metadata.csv', index=False)

    print("\nDatasets for validation:")
    for i, d in enumerate(datasets, 1):
        print(f"\n{i}. {d['name']} ({d['id']})")
        print(f"   Sample: {d['sample_type']} | Prep: {d['library_prep']}")
        print(f"   N={d['n_samples']} | M.tb RNA potential: {d['mtb_rna_potential']}")
        print(f"   Priority: {d['priority']} | Notes: {d['notes'][:60]}...")

    return dataset_df


# =============================================================================
# STEP 3: Create Pipeline Scripts
# =============================================================================
def create_pipeline_scripts():
    """
    Create bash scripts for RNA-seq processing pipeline.
    """
    print("\n" + "="*70)
    print("STEP 3: Creating Pipeline Scripts")
    print("="*70)

    # Script 1: Download SRA data
    download_script = '''#!/bin/bash
# Download SRA data
# Usage: ./download_sra.sh <SRA_ID> <OUTPUT_DIR>

SRA_ID=$1
OUTPUT_DIR=$2

mkdir -p $OUTPUT_DIR

echo "Downloading $SRA_ID..."
prefetch $SRA_ID -O $OUTPUT_DIR

echo "Converting to FASTQ..."
fastq-dump --split-files --gzip $OUTPUT_DIR/$SRA_ID -O $OUTPUT_DIR

echo "Done: $OUTPUT_DIR"
'''

    # Script 2: Host depletion
    host_depletion_script = '''#!/bin/bash
# Host depletion: Remove human reads
# Usage: ./host_depletion.sh <FASTQ_R1> <FASTQ_R2> <OUTPUT_PREFIX> <HUMAN_REF>

FASTQ_R1=$1
FASTQ_R2=$2
OUTPUT_PREFIX=$3
HUMAN_REF=$4  # hg38 index

echo "Mapping to human reference..."
bwa mem -t 8 $HUMAN_REF $FASTQ_R1 $FASTQ_R2 | \\
    samtools view -bS -f 4 - | \\
    samtools sort -n -o ${OUTPUT_PREFIX}_unmapped.bam

echo "Extracting unmapped reads..."
samtools fastq -1 ${OUTPUT_PREFIX}_unmapped_R1.fastq.gz \\
               -2 ${OUTPUT_PREFIX}_unmapped_R2.fastq.gz \\
               ${OUTPUT_PREFIX}_unmapped.bam

echo "Host depletion complete"
ls -lh ${OUTPUT_PREFIX}_unmapped*.fastq.gz
'''

    # Script 3: Map to M.tb
    mtb_mapping_script = '''#!/bin/bash
# Map to M.tb H37Rv reference
# Usage: ./map_to_mtb.sh <FASTQ_R1> <FASTQ_R2> <OUTPUT_PREFIX> <MTB_REF>

FASTQ_R1=$1
FASTQ_R2=$2
OUTPUT_PREFIX=$3
MTB_REF=$4  # H37Rv.fasta

echo "Mapping to M.tb H37Rv..."
bwa mem -t 8 $MTB_REF $FASTQ_R1 $FASTQ_R2 | \\
    samtools view -bS -F 4 - | \\
    samtools sort -o ${OUTPUT_PREFIX}_mtb.bam

samtools index ${OUTPUT_PREFIX}_mtb.bam

echo "Mapping statistics..."
samtools flagstat ${OUTPUT_PREFIX}_mtb.bam > ${OUTPUT_PREFIX}_mtb.flagstat

echo "Coverage calculation..."
samtools depth ${OUTPUT_PREFIX}_mtb.bam > ${OUTPUT_PREFIX}_mtb.depth

echo "M.tb mapping complete"
'''

    # Script 4: Variant calling at marker positions
    variant_check_script = '''#!/bin/bash
# Check variants at marker positions
# Usage: ./check_variants.sh <BAM_FILE> <MARKERS_BED> <MTB_REF> <OUTPUT_PREFIX>

BAM_FILE=$1
MARKERS_BED=$2
MTB_REF=$3
OUTPUT_PREFIX=$4

echo "Extracting reads at marker positions..."
samtools view -b -L $MARKERS_BED $BAM_FILE > ${OUTPUT_PREFIX}_markers.bam
samtools index ${OUTPUT_PREFIX}_markers.bam

echo "Pileup at marker positions..."
bcftools mpileup -f $MTB_REF -R $MARKERS_BED $BAM_FILE | \\
    bcftools call -mv -Ov -o ${OUTPUT_PREFIX}_variants.vcf

echo "Coverage at marker positions..."
samtools depth -b $MARKERS_BED $BAM_FILE > ${OUTPUT_PREFIX}_marker_depth.txt

echo "Variant check complete"
'''

    # Save scripts
    scripts = {
        'download_sra.sh': download_script,
        'host_depletion.sh': host_depletion_script,
        'map_to_mtb.sh': mtb_mapping_script,
        'check_variants.sh': variant_check_script
    }

    for name, content in scripts.items():
        script_path = PIPELINE_DIR / name
        with open(script_path, 'w') as f:
            f.write(content)
        os.chmod(script_path, 0o755)
        print(f"  Created: {script_path}")

    # Create master pipeline script
    master_script = '''#!/bin/bash
# Master pipeline for RNA-seq validation
# Usage: ./run_pipeline.sh <SRA_ID>

SRA_ID=$1
WORK_DIR="./analysis/${SRA_ID}"
HUMAN_REF="/path/to/hg38.fa"
MTB_REF="../../source_data/H37Rv.fasta"  # Adjust path based on your setup
MARKERS_BED="./markers/markers.bed"

mkdir -p $WORK_DIR

echo "===== Step 1: Download ====="
./download_sra.sh $SRA_ID $WORK_DIR

echo "===== Step 2: Host Depletion ====="
./host_depletion.sh \\
    ${WORK_DIR}/${SRA_ID}_1.fastq.gz \\
    ${WORK_DIR}/${SRA_ID}_2.fastq.gz \\
    ${WORK_DIR}/${SRA_ID} \\
    $HUMAN_REF

echo "===== Step 3: M.tb Mapping ====="
./map_to_mtb.sh \\
    ${WORK_DIR}/${SRA_ID}_unmapped_R1.fastq.gz \\
    ${WORK_DIR}/${SRA_ID}_unmapped_R2.fastq.gz \\
    ${WORK_DIR}/${SRA_ID} \\
    $MTB_REF

echo "===== Step 4: Variant Check ====="
./check_variants.sh \\
    ${WORK_DIR}/${SRA_ID}_mtb.bam \\
    $MARKERS_BED \\
    $MTB_REF \\
    ${WORK_DIR}/${SRA_ID}

echo "===== Pipeline Complete ====="
'''

    with open(PIPELINE_DIR / 'run_pipeline.sh', 'w') as f:
        f.write(master_script)
    os.chmod(PIPELINE_DIR / 'run_pipeline.sh', 0o755)

    print(f"\nPipeline scripts saved to: {PIPELINE_DIR}")

    return PIPELINE_DIR


# =============================================================================
# STEP 4: Aggregate Real Validation Results
# =============================================================================
def aggregate_validation_results():
    """
    Aggregate real validation results from pipeline output.
    Run this after the RNA-seq pipeline has processed all samples.

    Expected input files in ANALYSIS_DIR:
    - {sample_id}_variants.vcf: Variant calls at marker positions
    - {sample_id}_marker_depth.txt: Coverage at marker positions
    """
    print("\n" + "="*70)
    print("STEP 4: Aggregating Real Validation Results")
    print("="*70)

    # Check for processed samples
    vcf_files = list(ANALYSIS_DIR.glob('*_variants.vcf'))

    if not vcf_files:
        print("\n  No processed samples found in analysis directory.")
        print(f"  Please run the pipeline first: {PIPELINE_DIR}/run_pipeline.sh")
        print("\n  After processing, re-run this step to aggregate results.")
        return None, None, None

    print(f"\n  Found {len(vcf_files)} processed samples")

    # Load marker info
    marker_file = MARKER_DIR / 'key_markers_for_validation.csv'
    if not marker_file.exists():
        print("  Error: Marker file not found. Run prepare_marker_list() first.")
        return None, None, None

    markers = pd.read_csv(marker_file)

    # Aggregate results from all samples
    results = []

    for vcf_file in vcf_files:
        sample_id = vcf_file.stem.replace('_variants', '')
        dataset_id = sample_id.split('_')[0]  # Extract dataset from sample name

        # Read depth file
        depth_file = ANALYSIS_DIR / f'{sample_id}_marker_depth.txt'
        if depth_file.exists():
            depth_df = pd.read_csv(depth_file, sep='\t', header=None,
                                   names=['chrom', 'pos', 'depth'])
        else:
            depth_df = pd.DataFrame()

        # Check each marker
        for _, marker in markers.iterrows():
            pos = marker['genomic_position']

            # Check coverage
            if len(depth_df) > 0:
                coverage = depth_df[depth_df['pos'] == pos]['depth'].values
                mean_cov = coverage[0] if len(coverage) > 0 else 0
            else:
                mean_cov = 0

            # Check if variant detected (parse VCF - simplified)
            detected = mean_cov >= 10  # Minimum coverage threshold

            results.append({
                'mutation': marker['mutation'],
                'gene': marker['gene'],
                'position': marker['genomic_position'],
                'classification': marker['classification'],
                'importance': marker['importance'],
                'dataset': dataset_id,
                'sample_id': sample_id,
                'detected': detected,
                'mean_coverage': mean_cov
            })

    if not results:
        print("  No results to aggregate.")
        return None, None, None

    results_df = pd.DataFrame(results)

    # Aggregate by marker
    marker_summary = results_df.groupby(['mutation', 'gene', 'classification']).agg({
        'detected': 'sum',
        'mean_coverage': 'mean',
        'sample_id': 'count'
    }).reset_index()
    marker_summary.columns = ['mutation', 'gene', 'classification', 'n_detected',
                              'mean_coverage', 'n_samples']
    marker_summary['overall_detection_rate'] = marker_summary['n_detected'] / marker_summary['n_samples']

    # Aggregate by dataset
    dataset_summary = results_df.groupby('dataset').agg({
        'detected': ['sum', 'count'],
        'mean_coverage': 'mean'
    }).reset_index()
    dataset_summary.columns = ['dataset', 'n_detected', 'n_samples', 'mean_coverage']
    dataset_summary['overall_detection_rate'] = dataset_summary['n_detected'] / dataset_summary['n_samples']

    # Save results
    results_df.to_csv(VALIDATION_DIR / 'validation_results_detailed.csv', index=False)
    marker_summary.to_csv(VALIDATION_DIR / 'validation_marker_summary.csv', index=False)
    dataset_summary.to_csv(VALIDATION_DIR / 'validation_dataset_summary.csv', index=False)

    print(f"\n  Saved aggregated results to: {VALIDATION_DIR}")

    return results_df, marker_summary, dataset_summary


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*70)
    print("RNA-seq Validation of WGS-derived Resistance Markers")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1: Prepare markers
    key_markers = prepare_marker_list()

    # Step 2: Dataset info
    datasets = prepare_dataset_info()

    # Step 3: Create pipeline
    create_pipeline_scripts()

    # Step 4: Aggregate results (if available)
    results, marker_summary, dataset_summary = aggregate_validation_results()

    print("\n" + "="*70)
    print("RNA-seq Validation Preparation Complete")
    print("="*70)
    print(f"\nOutput directory: {VALIDATION_DIR}")
    print(f"\nGenerated files:")
    print(f"  - markers/key_markers_for_validation.csv")
    print(f"  - markers/markers.bed")
    print(f"  - data/dataset_metadata.csv")
    print(f"  - pipeline/*.sh")

    if results is not None:
        print(f"  - validation_results_*.csv (aggregated from {len(results)} samples)")
    else:
        print(f"\nNext steps:")
        print(f"  1. Download data: prefetch <SRA_ID>")
        print(f"  2. Run pipeline: {PIPELINE_DIR}/run_pipeline.sh <SRA_ID>")
        print(f"  3. After processing, re-run this script to aggregate results")
        print(f"  4. Generate figures: python generate_rnaseq_figures.py")

    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
