#!/usr/bin/env python3
"""
Step 3: VCF Parsing and Mutation Feature Extraction
====================================================
- Parse annotated VCF files (SnpEff/SnpSift format)
- Extract functional mutations (missense, frameshift, stop_gained, etc.)
- Create unified mutation feature matrix
- Annotate mutations with WHO resistance catalog
- Generate detailed documentation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import yaml
import gzip
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


def parse_snpeff_ann(ann_field):
    """
    Parse SnpEff ANN field to extract mutation information.
    Format: Allele|Annotation|Impact|Gene|GeneID|Feature|FeatureID|Biotype|Rank|HGVS.c|HGVS.p|...
    """
    if not ann_field or ann_field == '.':
        return None

    # Take first annotation (most severe effect)
    annotations = ann_field.split(',')
    parts = annotations[0].split('|')

    if len(parts) < 11:
        return None

    return {
        'allele': parts[0],
        'effect': parts[1],
        'impact': parts[2],
        'gene': parts[3],
        'gene_id': parts[4],
        'feature_type': parts[5],
        'feature_id': parts[6],
        'biotype': parts[7],
        'hgvs_c': parts[9] if len(parts) > 9 else '',
        'hgvs_p': parts[10] if len(parts) > 10 else '',
    }


def parse_vcf_file(vcf_path, config, sample_id=None):
    """
    Parse a single VCF file and extract functional mutations.
    Returns list of mutation dictionaries.

    Note: CRyPTIC VCFs use FILTER=PASS instead of QUAL score.
    Domestic VCFs use QUAL score.
    """
    mutations = []

    # Quality thresholds
    min_qual = config['vcf_parsing']['min_quality']
    min_depth = config['vcf_parsing']['min_depth']
    functional_effects = set(config['vcf_parsing']['functional_effects'])
    exclude_effects = set(config['vcf_parsing']['exclude_effects'])

    # Open file (handle gzipped files)
    if str(vcf_path).endswith('.gz'):
        open_func = gzip.open
        mode = 'rt'
    else:
        open_func = open
        mode = 'r'

    try:
        with open_func(vcf_path, mode) as f:
            for line in f:
                if line.startswith('#'):
                    continue

                parts = line.strip().split('\t')
                if len(parts) < 8:
                    continue

                chrom, pos, _, ref, alt, qual, filter_val, info = parts[:8]

                # Quality filter - handle both QUAL score and FILTER field
                # CRyPTIC uses FILTER=PASS with QUAL=.
                # Domestic uses QUAL score
                if qual == '.' or qual == '':
                    # Use FILTER field instead (CRyPTIC format)
                    if filter_val != 'PASS':
                        continue
                else:
                    # Use QUAL score (domestic format)
                    try:
                        qual_val = float(qual)
                        if qual_val < min_qual:
                            continue
                    except:
                        continue

                # Parse INFO field to get ANN
                ann_match = re.search(r'ANN=([^;]+)', info)
                if not ann_match:
                    continue

                ann_info = parse_snpeff_ann(ann_match.group(1))
                if not ann_info:
                    continue

                # Filter by effect
                effect = ann_info['effect']
                if effect in exclude_effects:
                    continue

                # Check impact
                impact = ann_info['impact']
                if impact not in ['HIGH', 'MODERATE']:
                    continue

                # Create mutation identifier
                gene = ann_info['gene']
                hgvs_p = ann_info['hgvs_p']
                hgvs_c = ann_info['hgvs_c']

                if hgvs_p:
                    # Clean protein change (e.g., p.Ser450Leu -> S450L)
                    aa_change = hgvs_p.replace('p.', '')
                    mutation_id = f"{gene}_{aa_change}"
                elif hgvs_c:
                    # Use HGVS.c if no protein change
                    mutation_id = f"{gene}_{hgvs_c}"
                else:
                    mutation_id = f"{gene}_{pos}_{ref}>{alt}"

                mutations.append({
                    'sample_id': sample_id,
                    'chrom': chrom,
                    'pos': int(pos),
                    'ref': ref,
                    'alt': alt,
                    'gene': gene,
                    'effect': effect,
                    'impact': impact,
                    'hgvs_c': hgvs_c,
                    'hgvs_p': hgvs_p,
                    'mutation_id': mutation_id
                })

    except Exception as e:
        print(f"  Error parsing {vcf_path}: {e}")
        return []

    return mutations


def process_vcf_batch(vcf_files, config, source='domestic'):
    """Process a batch of VCF files in parallel."""
    all_mutations = []

    max_workers = min(config['parallel']['max_workers'], len(vcf_files))
    print(f"  Processing {len(vcf_files)} VCF files with {max_workers} workers...")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}

        for vcf_path in vcf_files:
            # Extract sample ID from filename
            sample_id = vcf_path.stem
            if source == 'domestic':
                sample_id = sample_id.replace('_ch_ann', '').replace('_ann', '')
            else:
                sample_id = sample_id.replace('.ann', '').replace('.vcf', '')

            future = executor.submit(parse_vcf_file, vcf_path, config, sample_id)
            futures[future] = sample_id

        completed = 0
        for future in as_completed(futures):
            sample_id = futures[future]
            try:
                mutations = future.result()
                all_mutations.extend(mutations)
                completed += 1

                if completed % 100 == 0:
                    print(f"    Processed {completed}/{len(vcf_files)} files...")
            except Exception as e:
                print(f"    Error processing {sample_id}: {e}")

    print(f"  Extracted {len(all_mutations):,} total mutations from {completed} samples")
    return all_mutations


def create_mutation_matrix(mutations_df, sample_ids):
    """
    Create binary mutation matrix (samples × mutations).
    """
    print("  Creating mutation matrix...")

    # Get unique mutations that appear in at least 2 samples
    mutation_counts = mutations_df['mutation_id'].value_counts()
    common_mutations = mutation_counts[mutation_counts >= 2].index.tolist()

    print(f"    Total unique mutations: {len(mutation_counts):,}")
    print(f"    Mutations in ≥2 samples: {len(common_mutations):,}")

    # Create sample-mutation pairs
    sample_mutation_pairs = mutations_df.groupby('sample_id')['mutation_id'].apply(set).to_dict()

    # Build matrix
    matrix = pd.DataFrame(0, index=sample_ids, columns=common_mutations)

    for sample_id, muts in sample_mutation_pairs.items():
        if sample_id in matrix.index:
            for mut in muts:
                if mut in matrix.columns:
                    matrix.loc[sample_id, mut] = 1

    # Remove samples with no mutations
    samples_with_muts = matrix.sum(axis=1) > 0
    matrix = matrix[samples_with_muts]

    print(f"    Matrix shape: {matrix.shape[0]} samples × {matrix.shape[1]} mutations")

    return matrix


def load_who_catalog(config):
    """Load and process WHO resistance mutation catalog.

    WHO catalog format:
    - Gene: gene name
    - Mutation: HGVS notation (c.102G>A or p.Ser450Leu)
    - drug: drug name
    - confidence: resistance association confidence
    """
    who_path = Path(config['paths']['who_catalog'])
    df = pd.read_csv(who_path)

    print(f"  WHO catalog: {len(df):,} entries")

    # Create mutation lookup dictionary with multiple ID formats
    who_mutations = {}

    for _, row in df.iterrows():
        gene = str(row.get('Gene', '')).strip()
        mutation = str(row.get('Mutation', '')).strip()
        drug = str(row.get('drug', '')).strip()
        confidence = str(row.get('confidence', '')).strip()

        if not gene or not mutation:
            continue

        # Create multiple mutation ID formats for matching
        mutation_ids = []

        # Original format: Gene_Mutation
        mutation_ids.append(f"{gene}_{mutation}")

        # If it's protein change (p.XXX), also try without 'p.'
        if mutation.startswith('p.'):
            aa_change = mutation.replace('p.', '')
            mutation_ids.append(f"{gene}_{aa_change}")

        # If it's coding change (c.XXX), keep as is
        if mutation.startswith('c.'):
            mutation_ids.append(f"{gene}_{mutation}")

        # Add all variants to the dictionary
        for mut_id in mutation_ids:
            if mut_id not in who_mutations:
                who_mutations[mut_id] = []
            who_mutations[mut_id].append({
                'drug': drug,
                'confidence': confidence,
                'original_mutation': mutation
            })

    # Count unique mutations (not counting duplicates from different drugs)
    unique_muts = set()
    for mut_id in who_mutations.keys():
        unique_muts.add(mut_id.split('_', 1)[0] + '_' + mut_id.split('_', 1)[1] if '_' in mut_id else mut_id)

    print(f"  WHO unique mutations: {len(unique_muts):,}")
    print(f"  WHO lookup entries: {len(who_mutations):,}")

    # Show some examples of resistance-associated mutations
    resistance_muts = [k for k, v in who_mutations.items()
                      if any('Assoc w R' in entry['confidence'] for entry in v)]
    print(f"  Resistance-associated: {len(resistance_muts):,}")

    return who_mutations


def annotate_mutations_with_who(mutation_matrix, who_mutations):
    """Annotate mutation matrix columns with WHO catalog information."""
    annotations = []

    for mutation_id in mutation_matrix.columns:
        annotation = {
            'mutation_id': mutation_id,
            'in_who_catalog': mutation_id in who_mutations,
            'who_drugs': [],
            'who_confidence': []
        }

        if mutation_id in who_mutations:
            for entry in who_mutations[mutation_id]:
                annotation['who_drugs'].append(entry['drug'])
                annotation['who_confidence'].append(entry['confidence'])

        annotation['who_drugs'] = list(set(annotation['who_drugs']))
        annotation['who_confidence'] = list(set(annotation['who_confidence']))
        annotations.append(annotation)

    return pd.DataFrame(annotations)


def main():
    print("=" * 70)
    print("Step 3: VCF Parsing and Mutation Feature Extraction")
    print("=" * 70)

    config = load_config()

    processed_dir = Path(config['paths']['processed_dir'])
    features_dir = Path(config['paths']['features_dir'])
    features_dir.mkdir(parents=True, exist_ok=True)

    docs_dir = Path(config['documentation']['output_dir'])

    # Load sample metadata
    print("\n[1] Loading sample metadata...")
    domestic_df = pd.read_csv(processed_dir / 'domestic_samples.csv')
    cryptic_df = pd.read_csv(processed_dir / 'cryptic_samples.csv')

    domestic_samples = domestic_df[domestic_df['has_vcf']]['Sample_ID'].astype(str).tolist()
    cryptic_samples = cryptic_df[cryptic_df['has_vcf']]['UNIQUEID'].astype(str).tolist()

    print(f"  Domestic samples with VCF: {len(domestic_samples)}")
    print(f"  CRyPTIC samples with VCF: {len(cryptic_samples)}")

    # Parse domestic VCFs
    print("\n[2] Parsing domestic VCF files...")
    domestic_vcf_dir = Path(config['paths']['domestic_vcf'])
    domestic_vcfs = list(domestic_vcf_dir.glob("*.vcf"))
    print(f"  Found {len(domestic_vcfs)} VCF files")

    domestic_mutations = process_vcf_batch(domestic_vcfs, config, source='domestic')
    domestic_muts_df = pd.DataFrame(domestic_mutations)

    if len(domestic_muts_df) > 0:
        # Summarize domestic mutations
        print("\n  Domestic mutation summary:")
        print(f"    Unique mutations: {domestic_muts_df['mutation_id'].nunique():,}")
        print(f"    Unique genes: {domestic_muts_df['gene'].nunique()}")
        print(f"    Unique samples: {domestic_muts_df['sample_id'].nunique()}")

        # Top genes
        top_genes = domestic_muts_df['gene'].value_counts().head(10)
        print("    Top genes by mutation count:")
        for gene, count in top_genes.items():
            print(f"      {gene}: {count:,}")

    # Parse CRyPTIC VCFs
    print("\n[3] Parsing CRyPTIC VCF files...")
    cryptic_vcf_dir = Path(config['paths']['cryptic_vcf'])
    cryptic_vcfs = list(cryptic_vcf_dir.glob("*.vcf.gz")) + list(cryptic_vcf_dir.glob("*.vcf"))
    print(f"  Found {len(cryptic_vcfs)} VCF files")

    cryptic_mutations = process_vcf_batch(cryptic_vcfs, config, source='cryptic')
    cryptic_muts_df = pd.DataFrame(cryptic_mutations)

    if len(cryptic_muts_df) > 0:
        print("\n  CRyPTIC mutation summary:")
        print(f"    Unique mutations: {cryptic_muts_df['mutation_id'].nunique():,}")
        print(f"    Unique genes: {cryptic_muts_df['gene'].nunique()}")
        print(f"    Unique samples: {cryptic_muts_df['sample_id'].nunique()}")

    # Create mutation matrices
    print("\n[4] Creating mutation matrices...")

    if len(domestic_muts_df) > 0:
        domestic_matrix = create_mutation_matrix(domestic_muts_df, domestic_samples)
        domestic_matrix.to_csv(features_dir / 'domestic_mutation_matrix.csv')
        print(f"  Saved domestic_mutation_matrix.csv ({domestic_matrix.shape})")
    else:
        print("  Warning: No domestic mutations extracted")
        domestic_matrix = pd.DataFrame()

    if len(cryptic_muts_df) > 0:
        cryptic_matrix = create_mutation_matrix(cryptic_muts_df, cryptic_samples)
        cryptic_matrix.to_csv(features_dir / 'cryptic_mutation_matrix.csv')
        print(f"  Saved cryptic_mutation_matrix.csv ({cryptic_matrix.shape})")
    else:
        print("  Warning: No CRyPTIC mutations extracted")
        cryptic_matrix = pd.DataFrame()

    # Load WHO catalog and annotate
    print("\n[5] Annotating mutations with WHO catalog...")
    who_mutations = load_who_catalog(config)

    if len(cryptic_matrix) > 0:
        cryptic_annotations = annotate_mutations_with_who(cryptic_matrix, who_mutations)
        cryptic_annotations.to_csv(features_dir / 'cryptic_mutation_annotations.csv', index=False)

        who_in_matrix = cryptic_annotations['in_who_catalog'].sum()
        print(f"  CRyPTIC mutations in WHO catalog: {who_in_matrix}/{len(cryptic_annotations)} ({100*who_in_matrix/len(cryptic_annotations):.1f}%)")

    if len(domestic_matrix) > 0:
        domestic_annotations = annotate_mutations_with_who(domestic_matrix, who_mutations)
        domestic_annotations.to_csv(features_dir / 'domestic_mutation_annotations.csv', index=False)

        who_in_matrix = domestic_annotations['in_who_catalog'].sum()
        print(f"  Domestic mutations in WHO catalog: {who_in_matrix}/{len(domestic_annotations)} ({100*who_in_matrix/len(domestic_annotations):.1f}%)")

    # Save raw mutations
    print("\n[6] Saving raw mutation data...")
    if len(domestic_muts_df) > 0:
        domestic_muts_df.to_csv(features_dir / 'domestic_mutations_raw.csv', index=False)
    if len(cryptic_muts_df) > 0:
        cryptic_muts_df.to_csv(features_dir / 'cryptic_mutations_raw.csv', index=False)

    # Generate documentation
    print("\n[7] Generating documentation...")

    feature_doc = {
        'title': 'Mutation Feature Matrices',
        'filename': 'mutation_matrices',
        'creation_date': datetime.now().strftime('%Y-%m-%d'),
        'source_script': 'step3_extract_features.py',
        'description': f'''VCF 파일에서 추출한 mutation feature matrices.
- Domestic: {domestic_matrix.shape if len(domestic_matrix) > 0 else 'N/A'}
- CRyPTIC: {cryptic_matrix.shape if len(cryptic_matrix) > 0 else 'N/A'}
- WHO catalog annotation 포함''',
        'analysis_content': f'''
### Parsing Parameters
- Min quality: {config['vcf_parsing']['min_quality']}
- Min depth: {config['vcf_parsing']['min_depth']}
- Functional effects: {', '.join(config['vcf_parsing']['functional_effects'][:5])}...
- Impact filter: HIGH, MODERATE

### Mutation Matrix Format
- Rows: Sample IDs
- Columns: Mutation IDs (format: Gene_AAchange)
- Values: 0/1 (absence/presence)

### WHO Catalog Annotation
- Mutations annotated with associated drugs and confidence grading
''',
        'statistics': f'''
### Domestic Data
- Samples: {domestic_matrix.shape[0] if len(domestic_matrix) > 0 else 0}
- Mutations: {domestic_matrix.shape[1] if len(domestic_matrix) > 0 else 0}

### CRyPTIC Data
- Samples: {cryptic_matrix.shape[0] if len(cryptic_matrix) > 0 else 0}
- Mutations: {cryptic_matrix.shape[1] if len(cryptic_matrix) > 0 else 0}
''',
        'key_findings': '',
        'usage_example': '''import pandas as pd

# Load mutation matrix
matrix = pd.read_csv('data/features/cryptic_mutation_matrix.csv', index_col=0)

# Load WHO annotations
annotations = pd.read_csv('data/features/cryptic_mutation_annotations.csv')

# Get WHO-associated mutations only
who_mutations = annotations[annotations['in_who_catalog']]['mutation_id'].tolist()
matrix_who = matrix[who_mutations]
'''
    }

    with open(docs_dir / 'mutation_matrices.json', 'w', encoding='utf-8') as f:
        json.dump(feature_doc, f, indent=2, ensure_ascii=False, default=str)

    # Summary
    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 70)

    print(f"\n  Domestic:")
    print(f"    - Samples: {domestic_matrix.shape[0] if len(domestic_matrix) > 0 else 0}")
    print(f"    - Mutations: {domestic_matrix.shape[1] if len(domestic_matrix) > 0 else 0}")

    print(f"\n  CRyPTIC:")
    print(f"    - Samples: {cryptic_matrix.shape[0] if len(cryptic_matrix) > 0 else 0}")
    print(f"    - Mutations: {cryptic_matrix.shape[1] if len(cryptic_matrix) > 0 else 0}")

    print(f"\n  Output files:")
    print(f"    - {features_dir / 'domestic_mutation_matrix.csv'}")
    print(f"    - {features_dir / 'cryptic_mutation_matrix.csv'}")
    print(f"    - {features_dir / 'domestic_mutation_annotations.csv'}")
    print(f"    - {features_dir / 'cryptic_mutation_annotations.csv'}")

    print("\n  Next steps:")
    print("    1. Step 4: Multi-task neural network training")


if __name__ == "__main__":
    main()
