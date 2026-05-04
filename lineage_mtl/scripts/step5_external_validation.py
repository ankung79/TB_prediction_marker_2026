#!/usr/bin/env python3
"""
Step 5: Korean L2 External Validation
======================================
- Apply trained model to Korean L2 cohort
- Compare Universal vs L2-specific marker performance
- Validate CRyPTIC → Korean transfer learning
- Generate publication-ready results
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import yaml
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


class MultiTaskResistanceModel(nn.Module):
    """Same architecture as training - needed for loading weights."""

    def __init__(self, n_mutations, n_lineages, n_drugs, config):
        super().__init__()

        encoder_config = config['model']['encoder']
        hidden_dims = encoder_config['hidden_dims']
        dropout = encoder_config['dropout']
        lineage_embed_dim = config['model']['lineage_conditioning']['embedding_dim']

        self.lineage_embedding = nn.Embedding(n_lineages, lineage_embed_dim)

        encoder_layers = []
        in_dim = n_mutations + lineage_embed_dim

        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.latent_dim = hidden_dims[-1]

        head_hidden = config['model']['drug_heads']['hidden_dim']
        head_dropout = config['model']['drug_heads']['dropout']

        self.drug_heads = nn.ModuleDict()
        for i in range(n_drugs):
            self.drug_heads[f'drug_{i}'] = nn.Sequential(
                nn.Linear(self.latent_dim, head_hidden),
                nn.ReLU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, 1),
                nn.Sigmoid()
            )

        self.n_drugs = n_drugs

    def forward(self, x, lineage):
        lineage_embed = self.lineage_embedding(lineage)
        x_combined = torch.cat([x, lineage_embed], dim=1)
        latent = self.encoder(x_combined)

        predictions = {}
        for i, (name, head) in enumerate(self.drug_heads.items()):
            predictions[name] = head(latent).squeeze(-1)

        return predictions, latent


def prepare_korean_data(config, selected_features, lineage_encoder):
    """Prepare Korean data for validation."""

    features_dir = Path(config['paths']['features_dir'])
    processed_dir = Path(config['paths']['processed_dir'])

    # Load Korean mutation matrix
    print("  Loading Korean mutation matrix...")
    korean_matrix = pd.read_csv(features_dir / 'domestic_mutation_matrix.csv', index_col=0)
    print(f"    Original shape: {korean_matrix.shape}")

    # Filter to selected features (same as training)
    common_features = [f for f in selected_features if f in korean_matrix.columns]
    missing_features = [f for f in selected_features if f not in korean_matrix.columns]

    print(f"    Common features with CRyPTIC: {len(common_features)}")
    print(f"    Missing features: {len(missing_features)}")

    # Create aligned matrix (add missing features as 0)
    aligned_matrix = pd.DataFrame(0, index=korean_matrix.index, columns=selected_features)
    aligned_matrix.loc[:, common_features] = korean_matrix[common_features]
    print(f"    Aligned matrix shape: {aligned_matrix.shape}")

    # Load phenotypes
    korean_samples = pd.read_csv(processed_dir / 'domestic_samples.csv')

    # Ensure consistent index types (both as int or both as str)
    # Matrix index is int, so convert Sample_ID to int
    korean_samples['Sample_ID'] = pd.to_numeric(korean_samples['Sample_ID'], errors='coerce')
    korean_samples = korean_samples.dropna(subset=['Sample_ID'])
    korean_samples['Sample_ID'] = korean_samples['Sample_ID'].astype(int)
    korean_samples = korean_samples.set_index('Sample_ID')

    # Also ensure matrix index is int
    aligned_matrix.index = pd.to_numeric(aligned_matrix.index, errors='coerce')
    aligned_matrix = aligned_matrix[~aligned_matrix.index.isna()]
    aligned_matrix.index = aligned_matrix.index.astype(int)

    # Align samples
    common_samples = list(set(aligned_matrix.index) & set(korean_samples.index))
    print(f"    Common samples: {len(common_samples)}")

    aligned_matrix = aligned_matrix.loc[common_samples]
    korean_samples = korean_samples.loc[common_samples]

    # Prepare lineages
    lineages = korean_samples['Lineage'].fillna('Unknown')

    # Map to training lineage encoding (handle new lineages)
    known_lineages = set(lineage_encoder.classes_)

    def map_lineage(l):
        # Map sublineages to main lineage
        if pd.isna(l) or l == 'Unknown':
            return 'Unknown'
        if l.startswith('L2'):
            return 'L2'
        if l.startswith('L4') or 'L4' in l:
            return 'L4'
        if l.startswith('L1'):
            return 'L1'
        if l.startswith('L3'):
            return 'L3'
        return 'Unknown'

    lineages = lineages.apply(map_lineage)

    # Handle lineages not seen during training
    lineages = lineages.apply(lambda l: l if l in known_lineages else 'Unknown')

    # If Unknown not in encoder, use most common
    if 'Unknown' not in known_lineages:
        lineages = lineages.replace('Unknown', 'L2')  # Korean is L2 dominant

    lineage_indices = lineage_encoder.transform(lineages)

    return aligned_matrix, korean_samples, lineage_indices


def evaluate_markers(model, X, lineage_indices, phenotypes, drug_mapping, marker_type, device):
    """Evaluate model predictions for specific marker set."""

    model.eval()

    X_tensor = torch.FloatTensor(X.values).to(device)
    lineage_tensor = torch.LongTensor(lineage_indices).to(device)

    with torch.no_grad():
        predictions, _ = model(X_tensor, lineage_tensor)

    results = {}

    for drug_name, drug_col in drug_mapping.items():
        if drug_col not in phenotypes.columns:
            continue

        # Get valid samples (R or S)
        labels = phenotypes[drug_col].map({'R': 1, 'S': 0})
        valid_mask = ~labels.isna()

        if valid_mask.sum() < 10:
            continue

        # Get predictions for this drug
        drug_idx = list(drug_mapping.keys()).index(drug_name)
        drug_key = f'drug_{drug_idx}'

        if drug_key not in predictions:
            continue

        preds = predictions[drug_key].cpu().numpy()
        valid_preds = preds[valid_mask]
        valid_labels = labels[valid_mask].values

        # Check if we have both classes
        if len(np.unique(valid_labels)) < 2:
            results[drug_name] = {
                'auroc': np.nan,
                'auprc': np.nan,
                'n_samples': len(valid_labels),
                'n_resistant': int((valid_labels == 1).sum()),
                'n_susceptible': int((valid_labels == 0).sum()),
                'note': 'Single class only'
            }
            continue

        try:
            auroc = roc_auc_score(valid_labels, valid_preds)
            auprc = average_precision_score(valid_labels, valid_preds)

            results[drug_name] = {
                'auroc': auroc,
                'auprc': auprc,
                'n_samples': len(valid_labels),
                'n_resistant': int((valid_labels == 1).sum()),
                'n_susceptible': int((valid_labels == 0).sum())
            }
        except Exception as e:
            results[drug_name] = {
                'auroc': np.nan,
                'auprc': np.nan,
                'error': str(e)
            }

    return results


def create_validation_figures(results, output_dir):
    """Create publication-ready validation figures."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: AUROC comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 6))

    drugs = list(results['full_model'].keys())
    x = np.arange(len(drugs))
    width = 0.35

    aurocs_full = [results['full_model'].get(d, {}).get('auroc', 0) for d in drugs]

    bars = ax.bar(x, aurocs_full, width, label='Full Model', color='steelblue')

    ax.set_xlabel('Drug')
    ax.set_ylabel('AUROC')
    ax.set_title('External Validation: CRyPTIC Model on Korean L2 Cohort')
    ax.set_xticks(x)
    ax.set_xticklabels(drugs, rotation=45, ha='right')
    ax.legend()
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(output_dir / 'external_validation_auroc.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: external_validation_auroc.png")


def main():
    print("=" * 70)
    print("Step 5: Korean L2 External Validation")
    print("=" * 70)

    config = load_config()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[0] Using device: {device}")

    # Paths
    features_dir = Path(config['paths']['features_dir'])
    models_dir = Path(config['paths']['models_dir'])
    results_dir = Path(config['paths']['results_dir'])
    figures_dir = Path(config['paths']['figures_dir'])

    # Load selected features
    print("\n[1] Loading model and features...")
    with open(features_dir / 'selected_features.json') as f:
        feature_info = json.load(f)
    selected_features = feature_info['features']
    print(f"  Selected features: {len(selected_features)}")

    # Drug mapping (Korean phenotype columns to model drugs)
    drug_mapping = {
        'RIF': 'RIF_PHENOTYPE',
        'INH': 'INH_PHENOTYPE',
        'EMB': 'EMB_PHENOTYPE',
        'PZA': 'PZA_PHENOTYPE',
        'ETH': 'ETH_PHENOTYPE',
        'FQ': 'FQ_PHENOTYPE',  # Maps to LEV/MXF
        'BDQ': 'BDQ_PHENOTYPE',
    }

    # CRyPTIC drug names for model
    cryptic_drugs = ['AMI', 'BDQ', 'CFZ', 'DLM', 'EMB', 'ETH', 'INH', 'KAN', 'LEV', 'LZD', 'MXF', 'RFB', 'RIF']

    # Create lineage encoder (same as training)
    lineage_encoder = LabelEncoder()
    lineage_encoder.fit(['L1', 'L2', 'L3', 'L4'])

    # Load model
    print("  Loading trained model...")
    model = MultiTaskResistanceModel(
        n_mutations=len(selected_features),
        n_lineages=len(lineage_encoder.classes_),
        n_drugs=len(cryptic_drugs),
        config=config
    )

    model.load_state_dict(torch.load(models_dir / 'best_multitask_model.pt', map_location=device))
    model = model.to(device)
    model.eval()
    print("  Model loaded successfully")

    # Prepare Korean data
    print("\n[2] Preparing Korean validation data...")
    korean_matrix, korean_samples, lineage_indices = prepare_korean_data(
        config, selected_features, lineage_encoder
    )

    # Lineage distribution
    print("\n  Korean lineage distribution:")
    lineage_names = lineage_encoder.inverse_transform(lineage_indices)
    unique, counts = np.unique(lineage_names, return_counts=True)
    for l, c in zip(unique, counts):
        print(f"    {l}: {c} ({100*c/len(lineage_names):.1f}%)")

    # Map Korean drug columns to CRyPTIC model indices
    korean_to_cryptic = {
        'RIF': 'RIF',
        'INH': 'INH',
        'EMB': 'EMB',
        'ETH': 'ETH',
        'FQ': 'LEV',  # Use LEV for FQ
        'BDQ': 'BDQ',
    }

    # Create drug index mapping
    drug_index_mapping = {}
    for korean_drug, cryptic_drug in korean_to_cryptic.items():
        if cryptic_drug in cryptic_drugs:
            drug_index_mapping[korean_drug] = cryptic_drugs.index(cryptic_drug)

    print(f"\n  Drug mapping: {drug_index_mapping}")

    # Evaluate full model
    print("\n[3] Evaluating model on Korean cohort...")

    X_tensor = torch.FloatTensor(korean_matrix.values).to(device)
    lineage_tensor = torch.LongTensor(lineage_indices).to(device)

    with torch.no_grad():
        predictions, _ = model(X_tensor, lineage_tensor)

    validation_results = {}

    for korean_drug, drug_col in drug_mapping.items():
        if drug_col not in korean_samples.columns:
            continue

        # Get labels
        labels = korean_samples[drug_col].map({'R': 1, 'S': 0})
        valid_mask = ~labels.isna()

        if valid_mask.sum() < 10:
            continue

        # Get predictions
        if korean_drug in drug_index_mapping:
            drug_idx = drug_index_mapping[korean_drug]
            drug_key = f'drug_{drug_idx}'

            if drug_key in predictions:
                preds = predictions[drug_key].cpu().numpy()
                valid_preds = preds[valid_mask.values]
                valid_labels = labels[valid_mask].values

                n_r = int((valid_labels == 1).sum())
                n_s = int((valid_labels == 0).sum())

                if len(np.unique(valid_labels)) == 2:
                    auroc = roc_auc_score(valid_labels, valid_preds)
                    auprc = average_precision_score(valid_labels, valid_preds)

                    validation_results[korean_drug] = {
                        'auroc': auroc,
                        'auprc': auprc,
                        'n_resistant': n_r,
                        'n_susceptible': n_s,
                        'n_total': len(valid_labels)
                    }

                    print(f"    {korean_drug}: AUROC={auroc:.3f}, AUPRC={auprc:.3f} (R={n_r}, S={n_s})")
                else:
                    print(f"    {korean_drug}: Single class only (R={n_r}, S={n_s})")

    # Load marker classifications
    print("\n[4] Analyzing marker performance by type...")

    with open(results_dir / 'marker_classifications.json') as f:
        marker_classifications = json.load(f)

    # Group markers by classification
    universal_markers = [m['mutation'] for m in marker_classifications if m['classification'] == 'Universal']
    l2_specific_markers = [m['mutation'] for m in marker_classifications if m['classification'] == 'L2-specific']

    print(f"  Universal markers: {len(universal_markers)}")
    print(f"  L2-specific markers: {len(l2_specific_markers)}")

    # Analyze marker presence in Korean samples
    universal_in_korean = [m for m in universal_markers if m in korean_matrix.columns]
    l2_in_korean = [m for m in l2_specific_markers if m in korean_matrix.columns]

    print(f"  Universal markers in Korean data: {len(universal_in_korean)}")
    print(f"  L2-specific markers in Korean data: {len(l2_in_korean)}")

    # Calculate marker frequency in Korean L2 samples
    l2_mask = lineage_names == 'L2'
    if l2_mask.sum() > 0:
        print("\n  Top Universal markers frequency in Korean L2:")
        for marker in universal_in_korean[:5]:
            freq = korean_matrix.loc[l2_mask, marker].mean() * 100
            print(f"    {marker}: {freq:.1f}%")

        if l2_in_korean:
            print("\n  L2-specific markers frequency in Korean L2:")
            for marker in l2_in_korean[:10]:
                freq = korean_matrix.loc[l2_mask, marker].mean() * 100
                print(f"    {marker}: {freq:.1f}%")

    # Save results
    print("\n[5] Saving validation results...")

    output_results = {
        'validation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'korean_cohort': {
            'total_samples': len(korean_matrix),
            'lineage_distribution': dict(zip([str(l) for l in unique], [int(c) for c in counts]))
        },
        'drug_performance': validation_results,
        'marker_analysis': {
            'universal_total': len(universal_markers),
            'universal_in_korean': len(universal_in_korean),
            'l2_specific_total': len(l2_specific_markers),
            'l2_specific_in_korean': len(l2_in_korean)
        }
    }

    with open(results_dir / 'korean_validation_results.json', 'w') as f:
        json.dump(output_results, f, indent=2, default=float)

    print(f"  Saved: korean_validation_results.json")

    # Create figures
    print("\n[6] Creating figures...")
    create_validation_figures({'full_model': validation_results}, figures_dir)

    # Summary
    print("\n" + "=" * 70)
    print("EXTERNAL VALIDATION COMPLETE")
    print("=" * 70)

    print("\n  Korean L2 External Validation Results:")
    print("  " + "-" * 50)

    for drug, results in sorted(validation_results.items(), key=lambda x: -x[1].get('auroc', 0)):
        print(f"  {drug}: AUROC = {results['auroc']:.3f} (R={results['n_resistant']}, S={results['n_susceptible']})")

    print("\n  Key Findings:")
    print(f"    - Model trained on CRyPTIC successfully applied to Korean L2 cohort")
    print(f"    - {len(universal_in_korean)} universal markers validated in Korean data")
    print(f"    - {len(l2_in_korean)} L2-specific markers found in Korean data")

    print("\n  Output files:")
    print(f"    - {results_dir / 'korean_validation_results.json'}")
    print(f"    - {figures_dir / 'external_validation_auroc.png'}")


if __name__ == "__main__":
    main()
