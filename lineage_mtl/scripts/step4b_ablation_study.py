#!/usr/bin/env python3
"""
Step 4b: Ablation Study — Comparative Baselines
=================================================
Trains and evaluates multiple baseline models to demonstrate
the benefit of lineage-aware multi-task learning.

Models:
  A) MTNN + Lineage (existing best model — results loaded from cv_results.json)
  B) MTNN - No Lineage (lineage embedding removed)
  C) Single-task NN + Lineage (per-drug independent models with lineage)
  D) Single-task NN - No Lineage (per-drug, no lineage)
  E) XGBoost baseline (traditional ML)
  F) WHO catalog rule-based classifier

All models use identical 5-fold CV splits for fair comparison.

Usage:
    python lineage_mtl/scripts/step4b_ablation_study.py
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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import scipy.sparse as sp


def load_config():
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


# ============================================================
# Dataset
# ============================================================

class TBResistanceDataset(Dataset):
    """Dataset for TB drug resistance prediction."""

    def __init__(self, mutation_matrix, phenotypes, lineages, drug_columns):
        self.X = torch.FloatTensor(mutation_matrix.values)
        self.sample_ids = mutation_matrix.index.tolist()

        self.lineage_encoder = LabelEncoder()
        self.lineages = torch.LongTensor(
            self.lineage_encoder.fit_transform(lineages.fillna('Unknown'))
        )
        self.n_lineages = len(self.lineage_encoder.classes_)

        self.drug_columns = drug_columns
        self.y = {}
        self.masks = {}

        for drug in drug_columns:
            if drug in phenotypes.columns:
                labels = phenotypes[drug].map({'R': 1, 'S': 0}).values
                mask = ~pd.isna(labels)
                labels = np.nan_to_num(labels, nan=0)
                self.y[drug] = torch.FloatTensor(labels)
                self.masks[drug] = torch.BoolTensor(mask)
            else:
                self.y[drug] = torch.zeros(len(mutation_matrix))
                self.masks[drug] = torch.zeros(len(mutation_matrix), dtype=torch.bool)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            'X': self.X[idx],
            'lineage': self.lineages[idx],
            'y': {drug: self.y[drug][idx] for drug in self.drug_columns},
            'mask': {drug: self.masks[drug][idx] for drug in self.drug_columns}
        }


# ============================================================
# Model A: Multi-task + Lineage (original — loaded from results)
# Model B: Multi-task - No Lineage
# ============================================================

class MultiTaskModel(nn.Module):
    """Multi-task NN with optional lineage embedding."""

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
# Model C/D: Single-task NN (one model per drug)
# ============================================================

class SingleTaskModel(nn.Module):
    """Single-task NN for one drug, with optional lineage embedding."""

    def __init__(self, n_mutations, n_lineages, config, use_lineage=True):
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

        head_hidden = config['model']['drug_heads']['hidden_dim']
        head_dropout = config['model']['drug_heads']['dropout']
        self.head = nn.Sequential(
            nn.Linear(hidden_dims[-1], head_hidden),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, x, lineage):
        if self.use_lineage:
            lineage_embed = self.lineage_embedding(lineage)
            x_combined = torch.cat([x, lineage_embed], dim=1)
        else:
            x_combined = x
        latent = self.encoder(x_combined)
        return self.head(latent).squeeze(-1)


# ============================================================
# Training / Evaluation helpers
# ============================================================

def compute_class_weights(y, mask):
    valid_y = y[mask].numpy()
    if len(valid_y) == 0 or len(np.unique(valid_y)) < 2:
        return 1.0
    n_pos = (valid_y == 1).sum()
    n_neg = (valid_y == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return min(n_neg / n_pos, 10.0)


def train_multitask_epoch(model, dataloader, optimizer, drug_columns, class_weights, device):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in dataloader:
        X = batch['X'].to(device)
        lineage = batch['lineage'].to(device)
        y = {k: v.to(device) for k, v in batch['y'].items()}
        mask = {k: v.to(device) for k, v in batch['mask'].items()}

        optimizer.zero_grad()
        predictions, _ = model(X, lineage)

        loss = 0
        n_valid = 0
        for i, drug in enumerate(drug_columns):
            drug_key = f'drug_{i}'
            if drug_key in predictions and mask[drug].sum() > 0:
                pred = predictions[drug_key][mask[drug]]
                target = y[drug][mask[drug]]
                drug_loss = nn.functional.binary_cross_entropy(pred, target, reduction='mean')
                loss += drug_loss
                n_valid += 1

        if n_valid > 0:
            loss = loss / n_valid
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate_multitask(model, dataloader, drug_columns, device):
    model.eval()
    all_preds = {drug: [] for drug in drug_columns}
    all_labels = {drug: [] for drug in drug_columns}
    all_masks = {drug: [] for drug in drug_columns}

    with torch.no_grad():
        for batch in dataloader:
            X = batch['X'].to(device)
            lineage = batch['lineage'].to(device)
            predictions, _ = model(X, lineage)

            for i, drug in enumerate(drug_columns):
                drug_key = f'drug_{i}'
                if drug_key in predictions:
                    all_preds[drug].extend(predictions[drug_key].cpu().numpy())
                    all_labels[drug].extend(batch['y'][drug].numpy())
                    all_masks[drug].extend(batch['mask'][drug].numpy())

    metrics = {}
    for drug in drug_columns:
        preds = np.array(all_preds[drug])
        labels = np.array(all_labels[drug])
        mask = np.array(all_masks[drug]).astype(bool)

        if mask.sum() > 10 and len(np.unique(labels[mask])) == 2:
            try:
                auroc = roc_auc_score(labels[mask], preds[mask])
                auprc = average_precision_score(labels[mask], preds[mask])
                metrics[drug] = {'auroc': auroc, 'auprc': auprc}
            except:
                metrics[drug] = {'auroc': 0.5, 'auprc': 0.0}
        else:
            metrics[drug] = {'auroc': 0.5, 'auprc': 0.0}
    return metrics


def train_and_evaluate_multitask(dataset, cryptic_matrix, drug_names, lineages,
                                 config, device, use_lineage, model_name, fold_indices):
    """Train multi-task model with given settings across pre-defined CV folds."""
    print(f"\n{'='*60}")
    print(f"  Training: {model_name} (use_lineage={use_lineage})")
    print(f"{'='*60}")

    batch_size = config['model']['training']['batch_size']
    lr = config['model']['training']['learning_rate']
    epochs = config['model']['training']['epochs']
    patience = config['model']['training']['early_stopping_patience']

    class_weights = {}
    for drug in drug_names:
        if drug in dataset.y:
            class_weights[drug] = compute_class_weights(dataset.y[drug], dataset.masks[drug])

    all_fold_metrics = []
    best_model_state = None
    best_avg_auroc = 0

    for fold_i, fold_data in enumerate(fold_indices):
        train_idx = fold_data['train_indices']
        val_idx = fold_data['val_indices']
        print(f"\n  Fold {fold_i+1}/{len(fold_indices)} — train: {len(train_idx)}, val: {len(val_idx)}")

        train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)

        model = MultiTaskModel(
            n_mutations=cryptic_matrix.shape[1],
            n_lineages=dataset.n_lineages,
            n_drugs=len(drug_names),
            config=config,
            use_lineage=use_lineage
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=lr,
                               weight_decay=config['model']['training']['weight_decay'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_val_auroc = 0
        patience_counter = 0

        for epoch in range(epochs):
            train_loss = train_multitask_epoch(model, train_loader, optimizer,
                                                drug_names, class_weights, device)
            val_metrics = evaluate_multitask(model, val_loader, drug_names, device)

            valid_aurocs = [m['auroc'] for m in val_metrics.values() if m['auroc'] > 0.5]
            avg_auroc = np.mean(valid_aurocs) if valid_aurocs else 0.5
            scheduler.step(1 - avg_auroc)

            if (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch+1}: loss={train_loss:.4f}, val_auroc={avg_auroc:.4f}")

            if avg_auroc > best_val_auroc:
                best_val_auroc = avg_auroc
                patience_counter = 0
                if avg_auroc > best_avg_auroc:
                    best_avg_auroc = avg_auroc
                    best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

        final_metrics = evaluate_multitask(model, val_loader, drug_names, device)
        all_fold_metrics.append(final_metrics)

        for drug, m in sorted(final_metrics.items(), key=lambda x: -x[1]['auroc']):
            if m['auroc'] > 0.5:
                print(f"      {drug}: AUROC={m['auroc']:.3f}")

    # Aggregate
    cv_results = {}
    for drug in drug_names:
        aurocs = [f[drug]['auroc'] for f in all_fold_metrics if drug in f]
        auprcs = [f[drug]['auprc'] for f in all_fold_metrics if drug in f]
        if aurocs:
            cv_results[drug] = {
                'auroc_mean': float(np.mean(aurocs)),
                'auroc_std': float(np.std(aurocs)),
                'auprc_mean': float(np.mean(auprcs)),
                'auprc_std': float(np.std(auprcs)),
                'fold_aurocs': [float(a) for a in aurocs]
            }

    return cv_results, best_model_state


def train_and_evaluate_singletask(dataset, cryptic_matrix, drug_names, lineages,
                                  config, device, use_lineage, model_name, fold_indices):
    """Train independent single-task models, one per drug."""
    print(f"\n{'='*60}")
    print(f"  Training: {model_name} (use_lineage={use_lineage})")
    print(f"{'='*60}")

    batch_size = config['model']['training']['batch_size']
    lr = config['model']['training']['learning_rate']
    epochs = config['model']['training']['epochs']
    patience = config['model']['training']['early_stopping_patience']

    all_drug_results = {}

    for drug_i, drug in enumerate(drug_names):
        if drug not in dataset.masks or dataset.masks[drug].sum() < 100:
            print(f"\n  Skipping {drug} (insufficient samples)")
            all_drug_results[drug] = {
                'auroc_mean': 0.5, 'auroc_std': 0.0,
                'auprc_mean': 0.0, 'auprc_std': 0.0
            }
            continue

        print(f"\n  Drug: {drug} ({drug_i+1}/{len(drug_names)})")
        weight = compute_class_weights(dataset.y[drug], dataset.masks[drug])

        fold_aurocs = []
        fold_auprcs = []

        for fold_i, fold_data in enumerate(fold_indices):
            train_idx = fold_data['train_indices']
            val_idx = fold_data['val_indices']

            train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)

            model = SingleTaskModel(
                n_mutations=cryptic_matrix.shape[1],
                n_lineages=dataset.n_lineages,
                config=config,
                use_lineage=use_lineage
            ).to(device)

            optimizer = optim.Adam(model.parameters(), lr=lr,
                                   weight_decay=config['model']['training']['weight_decay'])

            best_val_auroc = 0
            patience_counter = 0

            for epoch in range(epochs):
                # Train
                model.train()
                for batch in train_loader:
                    X = batch['X'].to(device)
                    lineage = batch['lineage'].to(device)
                    target = batch['y'][drug].to(device)
                    mask = batch['mask'][drug].to(device)

                    if mask.sum() == 0:
                        continue

                    optimizer.zero_grad()
                    pred = model(X, lineage)
                    loss = nn.functional.binary_cross_entropy(pred[mask], target[mask])
                    loss.backward()
                    optimizer.step()

                # Validate
                model.eval()
                val_preds, val_labels, val_masks = [], [], []
                with torch.no_grad():
                    for batch in val_loader:
                        X = batch['X'].to(device)
                        lineage = batch['lineage'].to(device)
                        pred = model(X, lineage)
                        val_preds.extend(pred.cpu().numpy())
                        val_labels.extend(batch['y'][drug].numpy())
                        val_masks.extend(batch['mask'][drug].numpy())

                val_preds = np.array(val_preds)
                val_labels = np.array(val_labels)
                val_masks = np.array(val_masks).astype(bool)

                if val_masks.sum() > 10 and len(np.unique(val_labels[val_masks])) == 2:
                    auroc = roc_auc_score(val_labels[val_masks], val_preds[val_masks])
                else:
                    auroc = 0.5

                if auroc > best_val_auroc:
                    best_val_auroc = auroc
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            # Final eval
            model.eval()
            val_preds, val_labels, val_masks = [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    X = batch['X'].to(device)
                    lineage = batch['lineage'].to(device)
                    pred = model(X, lineage)
                    val_preds.extend(pred.cpu().numpy())
                    val_labels.extend(batch['y'][drug].numpy())
                    val_masks.extend(batch['mask'][drug].numpy())

            val_preds = np.array(val_preds)
            val_labels = np.array(val_labels)
            val_masks = np.array(val_masks).astype(bool)

            if val_masks.sum() > 10 and len(np.unique(val_labels[val_masks])) == 2:
                auroc = roc_auc_score(val_labels[val_masks], val_preds[val_masks])
                auprc = average_precision_score(val_labels[val_masks], val_preds[val_masks])
            else:
                auroc, auprc = 0.5, 0.0

            fold_aurocs.append(auroc)
            fold_auprcs.append(auprc)

        all_drug_results[drug] = {
            'auroc_mean': float(np.mean(fold_aurocs)),
            'auroc_std': float(np.std(fold_aurocs)),
            'auprc_mean': float(np.mean(fold_auprcs)),
            'auprc_std': float(np.std(fold_auprcs)),
            'fold_aurocs': [float(a) for a in fold_aurocs]
        }
        print(f"    AUROC={np.mean(fold_aurocs):.3f}±{np.std(fold_aurocs):.3f}")

    return all_drug_results


def evaluate_xgboost(dataset, cryptic_matrix, drug_names, fold_indices):
    """XGBoost baseline (no lineage feature, mutations only)."""
    print(f"\n{'='*60}")
    print(f"  Training: XGBoost Baseline")
    print(f"{'='*60}")

    X_np = dataset.X.numpy()
    lineage_onehot = np.zeros((len(dataset), dataset.n_lineages))
    for i, l in enumerate(dataset.lineages.numpy()):
        lineage_onehot[i, l] = 1
    X_with_lineage = np.hstack([X_np, lineage_onehot])

    all_drug_results = {}

    for drug_i, drug in enumerate(drug_names):
        if drug not in dataset.masks or dataset.masks[drug].sum() < 100:
            all_drug_results[drug] = {
                'auroc_mean': 0.5, 'auroc_std': 0.0,
                'auprc_mean': 0.0, 'auprc_std': 0.0
            }
            continue

        print(f"\n  Drug: {drug} ({drug_i+1}/{len(drug_names)})")
        y_np = dataset.y[drug].numpy()
        mask_np = dataset.masks[drug].numpy().astype(bool)

        fold_aurocs = []
        fold_auprcs = []

        for fold_i, fold_data in enumerate(fold_indices):
            train_idx = np.array(fold_data['train_indices'])
            val_idx = np.array(fold_data['val_indices'])

            # Filter to valid samples
            train_valid = train_idx[mask_np[train_idx]]
            val_valid = val_idx[mask_np[val_idx]]

            if len(train_valid) < 50 or len(val_valid) < 10:
                fold_aurocs.append(0.5)
                fold_auprcs.append(0.0)
                continue

            X_train = X_with_lineage[train_valid]
            y_train = y_np[train_valid]
            X_val = X_with_lineage[val_valid]
            y_val = y_np[val_valid]

            if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
                fold_aurocs.append(0.5)
                fold_auprcs.append(0.0)
                continue

            clf = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                max_features='sqrt',
                random_state=42
            )
            clf.fit(X_train, y_train)

            proba = clf.predict_proba(X_val)[:, 1]
            auroc = roc_auc_score(y_val, proba)
            auprc = average_precision_score(y_val, proba)
            fold_aurocs.append(auroc)
            fold_auprcs.append(auprc)

        all_drug_results[drug] = {
            'auroc_mean': float(np.mean(fold_aurocs)),
            'auroc_std': float(np.std(fold_aurocs)),
            'auprc_mean': float(np.mean(fold_auprcs)),
            'auprc_std': float(np.std(fold_auprcs)),
            'fold_aurocs': [float(a) for a in fold_aurocs]
        }
        print(f"    AUROC={np.mean(fold_aurocs):.3f}±{np.std(fold_aurocs):.3f}")

    return all_drug_results


def evaluate_who_catalog(dataset, cryptic_matrix, drug_names, fold_indices,
                         who_annotations_path):
    """WHO mutation catalogue rule-based classifier."""
    print(f"\n{'='*60}")
    print(f"  Evaluating: WHO Catalog Rule-Based Classifier")
    print(f"{'='*60}")

    who_annotations = pd.read_csv(who_annotations_path)
    who_mutations = who_annotations[who_annotations['in_who_catalog']]

    # Build drug → mutation mapping from WHO catalog
    # WHO annotation columns may vary; try to map mutations to drugs
    # We use a simple approach: if a WHO-catalog mutation is present, predict resistant
    drug_who_mutations = {}
    feature_cols = cryptic_matrix.columns.tolist()

    # Parse mutation annotations to get drug associations
    # The WHO catalog encodes drug info in gene names (rpoB→RIF, katG→INH, etc.)
    gene_drug_map = {
        'rpoB': ['RIF', 'RFB'],
        'katG': ['INH'],
        'inhA': ['INH', 'ETH'],
        'fabG1': ['INH', 'ETH'],
        'ahpC': ['INH'],
        'embB': ['EMB'],
        'embA': ['EMB'],
        'embC': ['EMB'],
        'pncA': ['PZA'],
        'rpsA': ['PZA'],
        'panD': ['PZA'],
        'gyrA': ['LEV', 'MXF'],
        'gyrB': ['LEV', 'MXF'],
        'rrs': ['AMI', 'KAN'],
        'eis': ['KAN'],
        'tlyA': ['AMI', 'KAN'],
        'ethA': ['ETH'],
        'ethR': ['ETH'],
        'Rv0678': ['BDQ', 'CFZ'],
        'atpE': ['BDQ'],
        'pepQ': ['BDQ', 'CFZ'],
        'ddn': ['DLM'],
        'fbiA': ['DLM'],
        'fbiB': ['DLM'],
        'fbiC': ['DLM'],
        'fgd1': ['DLM'],
        'rplC': ['LZD'],
        'rrl': ['LZD'],
        'mshA': ['ETH'],
    }

    # Map WHO mutations to drugs
    for drug in drug_names:
        drug_who_mutations[drug] = []

    for _, row in who_mutations.iterrows():
        mut_id = row['mutation_id']
        if mut_id not in feature_cols:
            continue

        # Try to extract gene name from mutation_id
        gene = mut_id.split('_')[0] if '_' in mut_id else mut_id.split(':')[0] if ':' in mut_id else ''

        # Also check annotation columns
        gene_col = None
        for col in ['gene', 'Gene', 'GENE', 'gene_name']:
            if col in who_annotations.columns:
                gene_col = col
                break

        if gene_col and pd.notna(row.get(gene_col)):
            gene = str(row[gene_col])

        for g, drugs in gene_drug_map.items():
            if g.lower() in gene.lower():
                for d in drugs:
                    if d in drug_names and mut_id not in drug_who_mutations[d]:
                        drug_who_mutations[d].append(mut_id)

    for drug, muts in drug_who_mutations.items():
        print(f"  {drug}: {len(muts)} WHO catalog mutations mapped")

    # Evaluate: predict resistant if ANY mapped WHO mutation is present
    X_np = dataset.X.numpy()
    all_drug_results = {}

    for drug in drug_names:
        if drug not in dataset.masks or dataset.masks[drug].sum() < 100:
            all_drug_results[drug] = {
                'auroc_mean': 0.5, 'auroc_std': 0.0,
                'auprc_mean': 0.0, 'auprc_std': 0.0
            }
            continue

        who_muts = drug_who_mutations[drug]
        if len(who_muts) == 0:
            all_drug_results[drug] = {
                'auroc_mean': 0.5, 'auroc_std': 0.0,
                'auprc_mean': 0.0, 'auprc_std': 0.0,
                'note': 'No WHO mutations mapped'
            }
            continue

        # Get mutation column indices
        mut_indices = [feature_cols.index(m) for m in who_muts if m in feature_cols]
        if len(mut_indices) == 0:
            all_drug_results[drug] = {
                'auroc_mean': 0.5, 'auroc_std': 0.0,
                'auprc_mean': 0.0, 'auprc_std': 0.0
            }
            continue

        # WHO score = number of resistance mutations present (used as continuous score for AUROC)
        who_scores = X_np[:, mut_indices].sum(axis=1)

        y_np = dataset.y[drug].numpy()
        mask_np = dataset.masks[drug].numpy().astype(bool)

        fold_aurocs = []
        fold_auprcs = []

        for fold_data in fold_indices:
            val_idx = np.array(fold_data['val_indices'])
            val_valid = val_idx[mask_np[val_idx]]

            if len(val_valid) < 10:
                fold_aurocs.append(0.5)
                fold_auprcs.append(0.0)
                continue

            y_val = y_np[val_valid]
            scores_val = who_scores[val_valid]

            if len(np.unique(y_val)) < 2:
                fold_aurocs.append(0.5)
                fold_auprcs.append(0.0)
                continue

            auroc = roc_auc_score(y_val, scores_val)
            auprc = average_precision_score(y_val, scores_val)
            fold_aurocs.append(auroc)
            fold_auprcs.append(auprc)

        all_drug_results[drug] = {
            'auroc_mean': float(np.mean(fold_aurocs)),
            'auroc_std': float(np.std(fold_aurocs)),
            'auprc_mean': float(np.mean(fold_auprcs)),
            'auprc_std': float(np.std(fold_auprcs)),
            'n_who_mutations': len(mut_indices),
            'fold_aurocs': [float(a) for a in fold_aurocs]
        }
        print(f"  {drug}: AUROC={np.mean(fold_aurocs):.3f}±{np.std(fold_aurocs):.3f} ({len(mut_indices)} mutations)")

    return all_drug_results


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("Step 4b: Ablation Study — Comparative Baselines")
    print("=" * 70)
    start_time = time.time()

    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Paths
    features_dir = Path(config['paths']['features_dir'])
    processed_dir = Path(config['paths']['processed_dir'])
    models_dir = Path(config['paths']['models_dir'])
    results_dir = Path(config['paths']['results_dir'])
    ablation_dir = results_dir / 'ablation'
    ablation_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load data (same as step4)
    # --------------------------------------------------------
    print("\n[1] Loading data...")
    cryptic_matrix = pd.read_csv(features_dir / 'cryptic_mutation_matrix.csv', index_col=0)
    print(f"  CRyPTIC matrix: {cryptic_matrix.shape}")

    # Feature selection — reuse selected_features.json from step4
    with open(features_dir / 'selected_features.json') as f:
        feature_info = json.load(f)
    selected_features = feature_info['features']
    # Only keep features that exist in the matrix
    available = [f for f in selected_features if f in cryptic_matrix.columns]
    cryptic_matrix = cryptic_matrix[available]
    print(f"  Selected features: {cryptic_matrix.shape[1]}")

    # Phenotypes and lineages
    cryptic_samples = pd.read_csv(processed_dir / 'cryptic_samples.csv')
    common_samples = list(set(cryptic_matrix.index.astype(str)) & set(cryptic_samples['UNIQUEID'].astype(str)))
    print(f"  Common samples: {len(common_samples)}")

    cryptic_matrix.index = cryptic_matrix.index.astype(str)
    cryptic_matrix = cryptic_matrix.loc[common_samples]
    cryptic_samples = cryptic_samples.set_index('UNIQUEID')
    cryptic_samples.index = cryptic_samples.index.astype(str)
    cryptic_samples = cryptic_samples.loc[common_samples]

    drug_columns = [col for col in cryptic_samples.columns if col.endswith('_BINARY_PHENOTYPE')]
    drug_names = [col.replace('_BINARY_PHENOTYPE', '') for col in drug_columns]
    print(f"  Drugs: {drug_names}")

    phenotypes = cryptic_samples[drug_columns].copy()
    phenotypes.columns = drug_names
    lineages = cryptic_samples['Lineage']

    main_lineages = config['lineages']['main_lineages']
    lineage_mask = lineages.isin(main_lineages)
    cryptic_matrix = cryptic_matrix[lineage_mask]
    phenotypes = phenotypes[lineage_mask]
    lineages = lineages[lineage_mask]
    print(f"  Samples after lineage filter: {len(cryptic_matrix)}")

    dataset = TBResistanceDataset(cryptic_matrix, phenotypes, lineages, drug_names)

    # --------------------------------------------------------
    # Load pre-computed CV fold indices (same folds for all models)
    # --------------------------------------------------------
    print("\n[2] Loading CV fold indices...")
    fold_indices_path = results_dir / 'lineage_analysis' / 'cv_fold_indices.json'

    if fold_indices_path.exists():
        with open(fold_indices_path) as f:
            fold_indices_raw = json.load(f)
        # Validate indices against current dataset size
        max_idx = len(dataset) - 1
        fold_indices = []
        for fold in fold_indices_raw:
            train_idx = [i for i in fold['train_indices'] if i <= max_idx]
            val_idx = [i for i in (fold.get('val_indices') or fold.get('test_indices', [])) if i <= max_idx]
            fold_indices.append({'train_indices': train_idx, 'val_indices': val_idx})
        print(f"  Loaded {len(fold_indices)} folds from file")
    else:
        print("  Generating new fold indices (StratifiedKFold)...")
        n_splits = config['evaluation']['cross_validation']['n_splits']
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config['random_seed'])
        fold_indices = []
        for train_idx, val_idx in skf.split(cryptic_matrix, lineages.values):
            fold_indices.append({
                'train_indices': train_idx.tolist(),
                'val_indices': val_idx.tolist()
            })
        print(f"  Generated {len(fold_indices)} folds")

    # --------------------------------------------------------
    # Model A: Load existing MTNN + Lineage results
    # --------------------------------------------------------
    print("\n[3] Model A: MTNN + Lineage (loading existing results)...")
    existing_cv = results_dir / 'cv_results.json'
    if existing_cv.exists():
        with open(existing_cv) as f:
            model_a_results = json.load(f)
        # Ensure consistent format
        for drug in model_a_results:
            if 'fold_aurocs' not in model_a_results[drug]:
                model_a_results[drug]['fold_aurocs'] = []
        print("  Loaded from cv_results.json")
        for drug in sorted(model_a_results, key=lambda d: -model_a_results[d]['auroc_mean']):
            r = model_a_results[drug]
            print(f"    {drug}: AUROC={r['auroc_mean']:.3f}±{r['auroc_std']:.3f}")
    else:
        print("  WARNING: cv_results.json not found. Training Model A...")
        model_a_results, model_a_state = train_and_evaluate_multitask(
            dataset, cryptic_matrix, drug_names, lineages,
            config, device, use_lineage=True, model_name="MTNN+Lineage", fold_indices=fold_indices
        )

    # --------------------------------------------------------
    # Model B: MTNN - No Lineage
    # --------------------------------------------------------
    model_b_results, model_b_state = train_and_evaluate_multitask(
        dataset, cryptic_matrix, drug_names, lineages,
        config, device, use_lineage=False, model_name="MTNN-NoLineage", fold_indices=fold_indices
    )
    if model_b_state:
        torch.save(model_b_state, models_dir / 'ablation_mtnn_no_lineage.pt')

    # --------------------------------------------------------
    # Model C: Single-task + Lineage
    # --------------------------------------------------------
    model_c_results = train_and_evaluate_singletask(
        dataset, cryptic_matrix, drug_names, lineages,
        config, device, use_lineage=True, model_name="SingleTask+Lineage", fold_indices=fold_indices
    )

    # --------------------------------------------------------
    # Model D: Single-task - No Lineage
    # --------------------------------------------------------
    model_d_results = train_and_evaluate_singletask(
        dataset, cryptic_matrix, drug_names, lineages,
        config, device, use_lineage=False, model_name="SingleTask-NoLineage", fold_indices=fold_indices
    )

    # --------------------------------------------------------
    # Model E: XGBoost
    # --------------------------------------------------------
    model_e_results = evaluate_xgboost(dataset, cryptic_matrix, drug_names, fold_indices)

    # --------------------------------------------------------
    # Model F: WHO Catalog Rule-Based
    # --------------------------------------------------------
    who_path = features_dir / 'cryptic_mutation_annotations.csv'
    if who_path.exists():
        model_f_results = evaluate_who_catalog(
            dataset, cryptic_matrix, drug_names, fold_indices, who_path
        )
    else:
        print("\n  WARNING: cryptic_mutation_annotations.csv not found, skipping WHO baseline")
        model_f_results = {}

    # --------------------------------------------------------
    # Compile & Save Results
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("  ABLATION STUDY RESULTS SUMMARY")
    print("=" * 70)

    all_results = {
        'A_MTNN_Lineage': model_a_results,
        'B_MTNN_NoLineage': model_b_results,
        'C_SingleTask_Lineage': model_c_results,
        'D_SingleTask_NoLineage': model_d_results,
        'E_XGBoost': model_e_results,
        'F_WHO_Catalog': model_f_results,
    }

    # Print comparison table
    print(f"\n{'Drug':<6}", end="")
    model_labels = ['A:MT+Lin', 'B:MT-Lin', 'C:ST+Lin', 'D:ST-Lin', 'E:XGB', 'F:WHO']
    for label in model_labels:
        print(f"  {label:>10}", end="")
    print(f"  {'Δ(A-B)':>8}")
    print("-" * 88)

    delta_summary = {}
    for drug in drug_names:
        print(f"{drug:<6}", end="")
        aurocs = []
        for model_key in all_results:
            r = all_results[model_key].get(drug, {})
            auroc = r.get('auroc_mean', 0.5)
            aurocs.append(auroc)
            print(f"  {auroc:>10.3f}", end="")

        # Delta A - B (lineage contribution)
        a_auroc = all_results['A_MTNN_Lineage'].get(drug, {}).get('auroc_mean', 0.5)
        b_auroc = all_results['B_MTNN_NoLineage'].get(drug, {}).get('auroc_mean', 0.5)
        delta = a_auroc - b_auroc
        delta_summary[drug] = delta
        sign = '+' if delta >= 0 else ''
        print(f"  {sign}{delta:>7.3f}")

    print("-" * 88)

    # Average across drugs
    print(f"{'Mean':<6}", end="")
    for model_key in all_results:
        aurocs = [all_results[model_key].get(d, {}).get('auroc_mean', 0.5) for d in drug_names]
        print(f"  {np.mean(aurocs):>10.3f}", end="")
    avg_delta = np.mean(list(delta_summary.values()))
    sign = '+' if avg_delta >= 0 else ''
    print(f"  {sign}{avg_delta:>7.3f}")

    # Save
    output = {
        'ablation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset_info': {
            'n_samples': len(dataset),
            'n_features': cryptic_matrix.shape[1],
            'n_drugs': len(drug_names),
            'drugs': drug_names,
            'n_folds': len(fold_indices)
        },
        'models': {
            'A_MTNN_Lineage': {
                'description': 'Multi-task NN with lineage embedding (proposed model)',
                'results': model_a_results
            },
            'B_MTNN_NoLineage': {
                'description': 'Multi-task NN without lineage embedding (ablation)',
                'results': model_b_results
            },
            'C_SingleTask_Lineage': {
                'description': 'Single-task NN with lineage embedding (per-drug models)',
                'results': model_c_results
            },
            'D_SingleTask_NoLineage': {
                'description': 'Single-task NN without lineage embedding (simplest NN)',
                'results': model_d_results
            },
            'E_XGBoost': {
                'description': 'Gradient Boosting (XGBoost-style) with lineage one-hot',
                'results': model_e_results
            },
            'F_WHO_Catalog': {
                'description': 'WHO mutation catalogue rule-based classifier',
                'results': model_f_results
            }
        },
        'lineage_contribution': delta_summary,
        'elapsed_seconds': time.time() - start_time
    }

    output_path = ablation_dir / 'ablation_results.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\n  Saved: {output_path}")

    # Save comparison table as CSV for easy import into manuscript
    rows = []
    for drug in drug_names:
        row = {'Drug': drug}
        for model_key in all_results:
            r = all_results[model_key].get(drug, {})
            short = model_key.split('_', 1)[0]  # A, B, C, D, E, F
            row[f'{short}_AUROC'] = r.get('auroc_mean', np.nan)
            row[f'{short}_AUROC_std'] = r.get('auroc_std', np.nan)
            row[f'{short}_AUPRC'] = r.get('auprc_mean', np.nan)
            row[f'{short}_AUPRC_std'] = r.get('auprc_std', np.nan)
        row['Delta_AB'] = delta_summary.get(drug, np.nan)
        rows.append(row)

    df_table = pd.DataFrame(rows)
    csv_path = ablation_dir / 'ablation_comparison_table.csv'
    df_table.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"  Saved: {csv_path}")

    elapsed = time.time() - start_time
    print(f"\n  Total elapsed: {elapsed/3600:.1f} hours ({elapsed/60:.0f} minutes)")
    print("\n  Next: run step5b_ablation_external_validation.py for Korean cohort comparison")


if __name__ == "__main__":
    main()
