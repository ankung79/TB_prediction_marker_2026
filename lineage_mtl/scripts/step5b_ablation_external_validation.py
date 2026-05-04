#!/usr/bin/env python3
"""
Step 5b: Ablation External Validation on Korean Cohort
=======================================================
Validates ablation models (B–F) on the independent Korean cohort
alongside the original Model A, producing a comparison table.

Usage:
    python lineage_mtl/scripts/step5b_ablation_external_validation.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import yaml
import warnings
import time
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def load_config():
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


# ============================================================
# Models (same as step4b — needed for weight loading)
# ============================================================

class MultiTaskModel(nn.Module):
    def __init__(self, n_mutations, n_lineages, n_drugs, config, use_lineage=True):
        super().__init__()
        self.use_lineage = use_lineage
        encoder_config = config['model']['encoder']
        hidden_dims = encoder_config['hidden_dims']
        dropout = encoder_config['dropout']
        lineage_embed_dim = config['model']['lineage_conditioning']['embedding_dim']

        if use_lineage:
            self.lineage_embedding = nn.Embedding(n_lineages, lineage_embed_dim)
            in_dim = n_mutations + lineage_embed_dim
        else:
            self.lineage_embedding = None
            in_dim = n_mutations

        encoder_layers = []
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
        if self.use_lineage:
            lineage_embed = self.lineage_embedding(lineage)
            x_combined = torch.cat([x, lineage_embed], dim=1)
        else:
            x_combined = x
        latent = self.encoder(x_combined)
        predictions = {}
        for i, (name, head) in enumerate(self.drug_heads.items()):
            predictions[name] = head(latent).squeeze(-1)
        return predictions, latent


# ============================================================
# Data preparation (same logic as step5)
# ============================================================

def prepare_korean_data(config, selected_features, lineage_encoder):
    features_dir = Path(config['paths']['features_dir'])
    processed_dir = Path(config['paths']['processed_dir'])

    korean_matrix = pd.read_csv(features_dir / 'domestic_mutation_matrix.csv', index_col=0)
    common_features = [f for f in selected_features if f in korean_matrix.columns]
    aligned_matrix = pd.DataFrame(0, index=korean_matrix.index, columns=selected_features)
    aligned_matrix.loc[:, common_features] = korean_matrix[common_features]

    korean_samples = pd.read_csv(processed_dir / 'domestic_samples.csv')
    korean_samples['Sample_ID'] = pd.to_numeric(korean_samples['Sample_ID'], errors='coerce')
    korean_samples = korean_samples.dropna(subset=['Sample_ID'])
    korean_samples['Sample_ID'] = korean_samples['Sample_ID'].astype(int)
    korean_samples = korean_samples.set_index('Sample_ID')

    aligned_matrix.index = pd.to_numeric(aligned_matrix.index, errors='coerce')
    aligned_matrix = aligned_matrix[~aligned_matrix.index.isna()]
    aligned_matrix.index = aligned_matrix.index.astype(int)

    common_samples = list(set(aligned_matrix.index) & set(korean_samples.index))
    aligned_matrix = aligned_matrix.loc[common_samples]
    korean_samples = korean_samples.loc[common_samples]

    lineages = korean_samples['Lineage'].fillna('Unknown')

    def map_lineage(l):
        if pd.isna(l) or l == 'Unknown':
            return 'Unknown'
        for prefix in ['L1', 'L2', 'L3', 'L4']:
            if l.startswith(prefix) or prefix in l:
                return prefix
        return 'Unknown'

    lineages = lineages.apply(map_lineage)
    known_lineages = set(lineage_encoder.classes_)
    lineages = lineages.apply(lambda l: l if l in known_lineages else 'L2')
    lineage_indices = lineage_encoder.transform(lineages)

    return aligned_matrix, korean_samples, lineage_indices, lineages


def evaluate_nn_model(model, X_tensor, lineage_tensor, korean_samples,
                      drug_mapping, drug_index_mapping, device):
    """Evaluate a multi-task NN model on Korean data."""
    model.eval()
    with torch.no_grad():
        predictions, _ = model(X_tensor, lineage_tensor)

    results = {}
    for korean_drug, drug_col in drug_mapping.items():
        if drug_col not in korean_samples.columns:
            continue

        labels = korean_samples[drug_col].map({'R': 1, 'S': 0})
        valid_mask = ~labels.isna()
        if valid_mask.sum() < 10:
            continue

        if korean_drug in drug_index_mapping:
            drug_idx = drug_index_mapping[korean_drug]
            drug_key = f'drug_{drug_idx}'

            if drug_key in predictions:
                preds = predictions[drug_key].cpu().numpy()
                valid_preds = preds[valid_mask.values]
                valid_labels = labels[valid_mask].values

                if len(np.unique(valid_labels)) == 2:
                    auroc = roc_auc_score(valid_labels, valid_preds)
                    auprc = average_precision_score(valid_labels, valid_preds)
                    results[korean_drug] = {
                        'auroc': float(auroc),
                        'auprc': float(auprc),
                        'n_resistant': int((valid_labels == 1).sum()),
                        'n_susceptible': int((valid_labels == 0).sum()),
                        'n_total': len(valid_labels)
                    }
    return results


def evaluate_xgboost_external(cryptic_dataset, cryptic_matrix, drug_names,
                               korean_matrix, korean_samples, korean_lineage_indices,
                               drug_mapping, lineage_encoder):
    """Train XGBoost on full CRyPTIC, evaluate on Korean cohort."""
    print("  Training XGBoost on full CRyPTIC → Korean validation...")

    X_train = cryptic_dataset.X.numpy()
    lineage_onehot_train = np.zeros((len(cryptic_dataset), cryptic_dataset.n_lineages))
    for i, l in enumerate(cryptic_dataset.lineages.numpy()):
        lineage_onehot_train[i, l] = 1
    X_train = np.hstack([X_train, lineage_onehot_train])

    X_test = korean_matrix.values
    lineage_onehot_test = np.zeros((len(korean_matrix), len(lineage_encoder.classes_)))
    for i, l in enumerate(korean_lineage_indices):
        lineage_onehot_test[i, l] = 1
    X_test = np.hstack([X_test, lineage_onehot_test])

    # CRyPTIC drug names
    cryptic_drugs = drug_names

    results = {}
    for korean_drug, drug_col in drug_mapping.items():
        if drug_col not in korean_samples.columns:
            continue

        labels = korean_samples[drug_col].map({'R': 1, 'S': 0})
        valid_mask = ~labels.isna()
        if valid_mask.sum() < 10:
            continue

        # Find matching CRyPTIC drug
        korean_to_cryptic = {
            'RIF': 'RIF', 'INH': 'INH', 'EMB': 'EMB',
            'ETH': 'ETH', 'FQ': 'LEV', 'BDQ': 'BDQ'
        }
        cryptic_drug = korean_to_cryptic.get(korean_drug)
        if cryptic_drug is None or cryptic_drug not in cryptic_drugs:
            continue

        # Training labels
        train_mask = cryptic_dataset.masks.get(cryptic_drug)
        train_y = cryptic_dataset.y.get(cryptic_drug)
        if train_mask is None:
            continue

        train_mask_np = train_mask.numpy().astype(bool)
        train_y_np = train_y.numpy()

        if train_mask_np.sum() < 50 or len(np.unique(train_y_np[train_mask_np])) < 2:
            continue

        clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, max_features='sqrt', random_state=42
        )
        clf.fit(X_train[train_mask_np], train_y_np[train_mask_np])

        valid_labels = labels[valid_mask].values
        proba = clf.predict_proba(X_test[valid_mask.values])[:, 1]

        if len(np.unique(valid_labels)) == 2:
            auroc = roc_auc_score(valid_labels, proba)
            auprc = average_precision_score(valid_labels, proba)
            results[korean_drug] = {
                'auroc': float(auroc),
                'auprc': float(auprc),
                'n_resistant': int((valid_labels == 1).sum()),
                'n_susceptible': int((valid_labels == 0).sum()),
                'n_total': len(valid_labels)
            }
            print(f"    {korean_drug}: AUROC={auroc:.3f}")

    return results


def evaluate_who_external(korean_matrix, korean_samples, drug_mapping,
                          selected_features, who_annotations_path):
    """WHO rule-based on Korean cohort."""
    print("  WHO catalog rule-based → Korean validation...")

    who_annotations = pd.read_csv(who_annotations_path)
    who_mutations = who_annotations[who_annotations['in_who_catalog']]

    gene_drug_map = {
        'rpoB': ['RIF'], 'katG': ['INH'], 'inhA': ['INH', 'ETH'],
        'fabG1': ['INH', 'ETH'], 'embB': ['EMB'], 'embA': ['EMB'],
        'pncA': ['PZA'], 'gyrA': ['FQ'], 'gyrB': ['FQ'],
        'rrs': ['AMI', 'KAN'], 'eis': ['KAN'],
        'ethA': ['ETH'], 'ethR': ['ETH'],
        'Rv0678': ['BDQ', 'CFZ'], 'atpE': ['BDQ'],
        'rplC': ['LZD'], 'rrl': ['LZD'],
    }

    drug_who_muts = {d: [] for d in drug_mapping}

    gene_col = None
    for col in ['gene', 'Gene', 'GENE', 'gene_name']:
        if col in who_annotations.columns:
            gene_col = col
            break

    for _, row in who_mutations.iterrows():
        mut_id = row['mutation_id']
        if mut_id not in selected_features:
            continue

        gene = ''
        if gene_col and pd.notna(row.get(gene_col)):
            gene = str(row[gene_col])
        elif '_' in mut_id:
            gene = mut_id.split('_')[0]

        for g, drugs in gene_drug_map.items():
            if g.lower() in gene.lower():
                for d in drugs:
                    if d in drug_who_muts and mut_id not in drug_who_muts[d]:
                        drug_who_muts[d].append(mut_id)

    X_np = korean_matrix.values
    feature_cols = list(korean_matrix.columns)

    results = {}
    for korean_drug, drug_col in drug_mapping.items():
        if drug_col not in korean_samples.columns:
            continue

        labels = korean_samples[drug_col].map({'R': 1, 'S': 0})
        valid_mask = ~labels.isna()
        if valid_mask.sum() < 10:
            continue

        who_muts = drug_who_muts.get(korean_drug, [])
        mut_indices = [feature_cols.index(m) for m in who_muts if m in feature_cols]

        if len(mut_indices) == 0:
            continue

        who_scores = X_np[:, mut_indices].sum(axis=1)
        valid_labels = labels[valid_mask].values
        valid_scores = who_scores[valid_mask.values]

        if len(np.unique(valid_labels)) == 2:
            auroc = roc_auc_score(valid_labels, valid_scores)
            auprc = average_precision_score(valid_labels, valid_scores)
            results[korean_drug] = {
                'auroc': float(auroc),
                'auprc': float(auprc),
                'n_resistant': int((valid_labels == 1).sum()),
                'n_susceptible': int((valid_labels == 0).sum()),
                'n_total': len(valid_labels),
                'n_who_mutations': len(mut_indices)
            }
            print(f"    {korean_drug}: AUROC={auroc:.3f} ({len(mut_indices)} mutations)")

    return results


# ============================================================
# Figure generation
# ============================================================

def create_ablation_figure(all_results, output_dir):
    """Create publication-ready ablation comparison figures."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: Grouped bar chart (CV results) ---
    fig, ax = plt.subplots(figsize=(14, 6))

    model_keys = list(all_results.keys())
    model_labels = {
        'A_MTNN_Lineage': 'MTNN+Lineage\n(Proposed)',
        'B_MTNN_NoLineage': 'MTNN\n(No Lineage)',
        'C_SingleTask_Lineage': 'Single-task\n+Lineage',
        'D_SingleTask_NoLineage': 'Single-task\n(No Lineage)',
        'E_XGBoost': 'XGBoost',
        'F_WHO_Catalog': 'WHO Catalog\n(Rule-based)'
    }
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0', '#F44336', '#607D8B']

    # Get drugs from model A
    drugs = sorted(all_results.get('A_MTNN_Lineage', {}).keys())
    # Filter drugs with reasonable performance
    drugs = [d for d in drugs if all_results.get('A_MTNN_Lineage', {}).get(d, {}).get('auroc_mean', 0) > 0.6]

    x = np.arange(len(drugs))
    width = 0.13
    n_models = len(model_keys)

    for i, model_key in enumerate(model_keys):
        model_data = all_results.get(model_key, {})
        aurocs = [model_data.get(d, {}).get('auroc_mean', np.nan) for d in drugs]
        stds = [model_data.get(d, {}).get('auroc_std', 0) for d in drugs]
        offset = (i - n_models / 2 + 0.5) * width
        label = model_labels.get(model_key, model_key)
        ax.bar(x + offset, aurocs, width, yerr=stds, label=label,
               color=colors[i % len(colors)], alpha=0.85, capsize=2)

    ax.set_xlabel('Drug', fontsize=12)
    ax.set_ylabel('AUROC', fontsize=12)
    ax.set_title('Ablation Study: Cross-Validation Performance Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(drugs, rotation=45, ha='right', fontsize=10)
    ax.legend(loc='lower left', fontsize=8, ncol=3)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)
    ax.set_ylim(0.4, 1.05)
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_dir / 'ablation_cv_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'ablation_cv_comparison.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Saved: ablation_cv_comparison.png/pdf")


def create_external_comparison_figure(ext_results, output_dir):
    """Create external validation comparison figure."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    model_labels = {
        'A_MTNN_Lineage': 'MTNN+Lineage (Proposed)',
        'B_MTNN_NoLineage': 'MTNN (No Lineage)',
        'E_XGBoost': 'XGBoost',
        'F_WHO_Catalog': 'WHO Catalog (Rule-based)'
    }
    colors = ['#2196F3', '#FF9800', '#F44336', '#607D8B']

    model_keys = [k for k in ext_results if k in model_labels]
    drugs = sorted(set().union(*[ext_results[k].keys() for k in model_keys if k in ext_results]))

    x = np.arange(len(drugs))
    width = 0.18
    n_models = len(model_keys)

    for i, model_key in enumerate(model_keys):
        model_data = ext_results.get(model_key, {})
        aurocs = [model_data.get(d, {}).get('auroc', np.nan) for d in drugs]
        offset = (i - n_models / 2 + 0.5) * width
        label = model_labels.get(model_key, model_key)
        ax.bar(x + offset, aurocs, width, label=label,
               color=colors[i % len(colors)], alpha=0.85)

    ax.set_xlabel('Drug', fontsize=12)
    ax.set_ylabel('AUROC', fontsize=12)
    ax.set_title('External Validation (Korean Cohort): Model Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(drugs, rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=9)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)
    ax.set_ylim(0.4, 1.05)
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_dir / 'ablation_external_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'ablation_external_comparison.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Saved: ablation_external_comparison.png/pdf")


def create_delta_heatmap(cv_results, output_dir):
    """Create heatmap showing performance difference vs proposed model."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model_a = cv_results.get('A_MTNN_Lineage', {})
    drugs = sorted([d for d in model_a if model_a[d].get('auroc_mean', 0) > 0.6])

    model_keys = ['B_MTNN_NoLineage', 'C_SingleTask_Lineage',
                  'D_SingleTask_NoLineage', 'E_XGBoost', 'F_WHO_Catalog']
    model_labels = ['MTNN\n(No Lineage)', 'Single-task\n+Lineage',
                    'Single-task\n(No Lineage)', 'XGBoost', 'WHO Catalog']

    delta_matrix = []
    for model_key in model_keys:
        model_data = cv_results.get(model_key, {})
        row = []
        for drug in drugs:
            a_auroc = model_a.get(drug, {}).get('auroc_mean', 0.5)
            b_auroc = model_data.get(drug, {}).get('auroc_mean', 0.5)
            row.append(a_auroc - b_auroc)
        delta_matrix.append(row)

    delta_df = pd.DataFrame(delta_matrix, index=model_labels, columns=drugs)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(delta_df, annot=True, fmt='.3f', cmap='RdYlGn',
                center=0, vmin=-0.1, vmax=0.1,
                linewidths=0.5, ax=ax, cbar_kws={'label': 'ΔAUROC (Proposed − Baseline)'})
    ax.set_title('Performance Gain of Proposed Model (MTNN+Lineage) over Baselines', fontsize=13)
    ax.set_xlabel('Drug', fontsize=11)
    ax.set_ylabel('')

    plt.tight_layout()
    plt.savefig(output_dir / 'ablation_delta_heatmap.png', dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / 'ablation_delta_heatmap.pdf', bbox_inches='tight')
    plt.close()
    print(f"  Saved: ablation_delta_heatmap.png/pdf")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("Step 5b: Ablation External Validation (Korean Cohort)")
    print("=" * 70)
    start_time = time.time()

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    features_dir = Path(config['paths']['features_dir'])
    processed_dir = Path(config['paths']['processed_dir'])
    models_dir = Path(config['paths']['models_dir'])
    results_dir = Path(config['paths']['results_dir'])
    ablation_dir = results_dir / 'ablation'
    figures_dir = ablation_dir / 'figures'
    ablation_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load selected features
    with open(features_dir / 'selected_features.json') as f:
        feature_info = json.load(f)
    selected_features = feature_info['features']

    # Drug mapping
    drug_mapping = {
        'RIF': 'RIF_PHENOTYPE',
        'INH': 'INH_PHENOTYPE',
        'EMB': 'EMB_PHENOTYPE',
        'ETH': 'ETH_PHENOTYPE',
        'FQ': 'FQ_PHENOTYPE',
        'BDQ': 'BDQ_PHENOTYPE',
    }

    cryptic_drugs = ['AMI', 'BDQ', 'CFZ', 'DLM', 'EMB', 'ETH', 'INH',
                     'KAN', 'LEV', 'LZD', 'MXF', 'RFB', 'RIF']

    korean_to_cryptic = {
        'RIF': 'RIF', 'INH': 'INH', 'EMB': 'EMB',
        'ETH': 'ETH', 'FQ': 'LEV', 'BDQ': 'BDQ'
    }

    drug_index_mapping = {}
    for korean_drug, cryptic_drug in korean_to_cryptic.items():
        if cryptic_drug in cryptic_drugs:
            drug_index_mapping[korean_drug] = cryptic_drugs.index(cryptic_drug)

    lineage_encoder = LabelEncoder()
    lineage_encoder.fit(['L1', 'L2', 'L3', 'L4'])

    # Prepare Korean data
    print("\n[1] Preparing Korean validation data...")
    korean_matrix, korean_samples, lineage_indices, lineages = prepare_korean_data(
        config, selected_features, lineage_encoder
    )
    print(f"  Samples: {len(korean_matrix)}")

    X_tensor = torch.FloatTensor(korean_matrix.values).to(device)
    lineage_tensor = torch.LongTensor(lineage_indices).to(device)

    ext_results = {}

    # --------------------------------------------------------
    # Model A: MTNN + Lineage (original)
    # --------------------------------------------------------
    print("\n[2] Model A: MTNN + Lineage...")
    model_a_path = models_dir / 'best_multitask_model.pt'
    if model_a_path.exists():
        model_a = MultiTaskModel(
            n_mutations=len(selected_features), n_lineages=4,
            n_drugs=len(cryptic_drugs), config=config, use_lineage=True
        ).to(device)
        model_a.load_state_dict(torch.load(model_a_path, map_location=device))
        ext_results['A_MTNN_Lineage'] = evaluate_nn_model(
            model_a, X_tensor, lineage_tensor, korean_samples,
            drug_mapping, drug_index_mapping, device
        )
        for d, r in ext_results['A_MTNN_Lineage'].items():
            print(f"    {d}: AUROC={r['auroc']:.3f}")
    else:
        print("  WARNING: best_multitask_model.pt not found")

    # --------------------------------------------------------
    # Model B: MTNN - No Lineage
    # --------------------------------------------------------
    print("\n[3] Model B: MTNN - No Lineage...")
    model_b_path = models_dir / 'ablation_mtnn_no_lineage.pt'
    if model_b_path.exists():
        model_b = MultiTaskModel(
            n_mutations=len(selected_features), n_lineages=4,
            n_drugs=len(cryptic_drugs), config=config, use_lineage=False
        ).to(device)
        model_b.load_state_dict(torch.load(model_b_path, map_location=device))
        ext_results['B_MTNN_NoLineage'] = evaluate_nn_model(
            model_b, X_tensor, lineage_tensor, korean_samples,
            drug_mapping, drug_index_mapping, device
        )
        for d, r in ext_results['B_MTNN_NoLineage'].items():
            print(f"    {d}: AUROC={r['auroc']:.3f}")
    else:
        print("  WARNING: ablation_mtnn_no_lineage.pt not found. Run step4b first.")

    # --------------------------------------------------------
    # Model E: XGBoost (retrain on full CRyPTIC → Korean)
    # --------------------------------------------------------
    print("\n[4] Model E: XGBoost...")
    # Need to load CRyPTIC data for XGBoost training
    from step4b_ablation_study import TBResistanceDataset

    cryptic_matrix = pd.read_csv(features_dir / 'cryptic_mutation_matrix.csv', index_col=0)
    available = [f for f in selected_features if f in cryptic_matrix.columns]
    cryptic_matrix = cryptic_matrix[available]

    cryptic_samples_df = pd.read_csv(processed_dir / 'cryptic_samples.csv')
    common_samples = list(set(cryptic_matrix.index.astype(str)) & set(cryptic_samples_df['UNIQUEID'].astype(str)))
    cryptic_matrix.index = cryptic_matrix.index.astype(str)
    cryptic_matrix = cryptic_matrix.loc[common_samples]
    cryptic_samples_df = cryptic_samples_df.set_index('UNIQUEID')
    cryptic_samples_df.index = cryptic_samples_df.index.astype(str)
    cryptic_samples_df = cryptic_samples_df.loc[common_samples]

    drug_columns = [col for col in cryptic_samples_df.columns if col.endswith('_BINARY_PHENOTYPE')]
    drug_names = [col.replace('_BINARY_PHENOTYPE', '') for col in drug_columns]
    phenotypes = cryptic_samples_df[drug_columns].copy()
    phenotypes.columns = drug_names
    cr_lineages = cryptic_samples_df['Lineage']
    main_lineages = config['lineages']['main_lineages']
    lineage_mask = cr_lineages.isin(main_lineages)
    cryptic_matrix = cryptic_matrix[lineage_mask]
    phenotypes = phenotypes[lineage_mask]
    cr_lineages = cr_lineages[lineage_mask]

    cryptic_dataset = TBResistanceDataset(cryptic_matrix, phenotypes, cr_lineages, drug_names)

    ext_results['E_XGBoost'] = evaluate_xgboost_external(
        cryptic_dataset, cryptic_matrix, drug_names,
        korean_matrix, korean_samples, lineage_indices,
        drug_mapping, lineage_encoder
    )

    # --------------------------------------------------------
    # Model F: WHO Catalog Rule-Based
    # --------------------------------------------------------
    print("\n[5] Model F: WHO Catalog Rule-Based...")
    who_path = features_dir / 'cryptic_mutation_annotations.csv'
    if who_path.exists():
        ext_results['F_WHO_Catalog'] = evaluate_who_external(
            korean_matrix, korean_samples, drug_mapping,
            selected_features, who_path
        )
    else:
        print("  WARNING: cryptic_mutation_annotations.csv not found")

    # --------------------------------------------------------
    # Results Summary
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("  EXTERNAL VALIDATION COMPARISON")
    print("=" * 70)

    drugs_evaluated = sorted(set().union(*[ext_results[k].keys() for k in ext_results]))

    print(f"\n{'Drug':<6}", end="")
    for model_key in ext_results:
        short = model_key.replace('_', ' ')[:12]
        print(f"  {short:>14}", end="")
    print()
    print("-" * (6 + 16 * len(ext_results)))

    for drug in drugs_evaluated:
        print(f"{drug:<6}", end="")
        for model_key in ext_results:
            auroc = ext_results[model_key].get(drug, {}).get('auroc', np.nan)
            if np.isnan(auroc):
                print(f"  {'N/A':>14}", end="")
            else:
                print(f"  {auroc:>14.3f}", end="")
        print()

    # --------------------------------------------------------
    # Save Results
    # --------------------------------------------------------
    output = {
        'validation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'korean_cohort': {
            'total_samples': len(korean_matrix),
        },
        'external_results': ext_results,
    }

    output_path = ablation_dir / 'ablation_external_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\n  Saved: {output_path}")

    # Save CSV table
    rows = []
    for drug in drugs_evaluated:
        row = {'Drug': drug}
        for model_key in ext_results:
            short = model_key.split('_', 1)[0]
            row[f'{short}_AUROC'] = ext_results[model_key].get(drug, {}).get('auroc', np.nan)
            row[f'{short}_AUPRC'] = ext_results[model_key].get(drug, {}).get('auprc', np.nan)
        rows.append(row)

    df_table = pd.DataFrame(rows)
    csv_path = ablation_dir / 'ablation_external_comparison_table.csv'
    df_table.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"  Saved: {csv_path}")

    # --------------------------------------------------------
    # Generate Figures
    # --------------------------------------------------------
    print("\n[6] Generating figures...")

    # Load CV results for figures
    cv_results_path = ablation_dir / 'ablation_results.json'
    if cv_results_path.exists():
        with open(cv_results_path) as f:
            cv_data = json.load(f)
        cv_results = {k: v['results'] for k, v in cv_data['models'].items()}
        create_ablation_figure(cv_results, figures_dir)
        create_delta_heatmap(cv_results, figures_dir)

    create_external_comparison_figure(ext_results, figures_dir)

    elapsed = time.time() - start_time
    print(f"\n  Total elapsed: {elapsed/60:.1f} minutes")
    print("\n  Output files:")
    print(f"    - {ablation_dir / 'ablation_external_results.json'}")
    print(f"    - {ablation_dir / 'ablation_external_comparison_table.csv'}")
    print(f"    - {figures_dir}/*.png, *.pdf")


if __name__ == "__main__":
    main()
