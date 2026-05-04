#!/usr/bin/env python3
"""
Step 4: Multi-task Neural Network Training
===========================================
- Lineage-aware multi-task learning for drug resistance prediction
- Shared encoder + drug-specific heads + lineage conditioning
- Extract universal vs lineage-specific markers
- GPU-accelerated training with PyTorch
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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sp


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


class TBResistanceDataset(Dataset):
    """Dataset for TB drug resistance prediction."""

    def __init__(self, mutation_matrix, phenotypes, lineages, drug_columns):
        """
        Args:
            mutation_matrix: DataFrame (samples × mutations)
            phenotypes: DataFrame with drug phenotype columns
            lineages: Series with lineage labels
            drug_columns: List of drug column names
        """
        self.X = torch.FloatTensor(mutation_matrix.values)
        self.sample_ids = mutation_matrix.index.tolist()

        # Encode lineages
        self.lineage_encoder = LabelEncoder()
        self.lineages = torch.LongTensor(
            self.lineage_encoder.fit_transform(lineages.fillna('Unknown'))
        )
        self.n_lineages = len(self.lineage_encoder.classes_)

        # Prepare drug labels (multi-task)
        self.drug_columns = drug_columns
        self.y = {}
        self.masks = {}  # Valid samples for each drug

        for drug in drug_columns:
            if drug in phenotypes.columns:
                # Convert R/S to 1/0, mask unknown
                labels = phenotypes[drug].map({'R': 1, 'S': 0}).values
                mask = ~pd.isna(labels)
                labels = np.nan_to_num(labels, nan=0)

                self.y[drug] = torch.FloatTensor(labels)
                self.masks[drug] = torch.BoolTensor(mask)
            else:
                # Drug not available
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


class MultiTaskResistanceModel(nn.Module):
    """
    Multi-task neural network for drug resistance prediction.

    Architecture:
    - Shared encoder: mutation features -> latent representation
    - Lineage embedding: lineage -> embedding vector
    - Drug-specific heads: latent + lineage -> drug resistance probability
    """

    def __init__(self, n_mutations, n_lineages, n_drugs, config):
        super().__init__()

        encoder_config = config['model']['encoder']
        hidden_dims = encoder_config['hidden_dims']
        dropout = encoder_config['dropout']
        lineage_embed_dim = config['model']['lineage_conditioning']['embedding_dim']

        # Lineage embedding
        self.lineage_embedding = nn.Embedding(n_lineages, lineage_embed_dim)

        # Shared encoder
        encoder_layers = []
        in_dim = n_mutations + lineage_embed_dim  # Concatenate mutation + lineage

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

        # Drug-specific heads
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
        """
        Args:
            x: mutation features (batch, n_mutations)
            lineage: lineage indices (batch,)

        Returns:
            predictions: dict of drug predictions
            latent: latent representation for interpretation
        """
        # Get lineage embedding
        lineage_embed = self.lineage_embedding(lineage)

        # Concatenate mutation features with lineage embedding
        x_combined = torch.cat([x, lineage_embed], dim=1)

        # Encode
        latent = self.encoder(x_combined)

        # Drug-specific predictions
        predictions = {}
        for i, (name, head) in enumerate(self.drug_heads.items()):
            predictions[name] = head(latent).squeeze(-1)

        return predictions, latent

    def get_attention_weights(self, x, lineage):
        """Get feature importance via gradient-based attribution."""
        x.requires_grad_(True)
        predictions, _ = self.forward(x, lineage)

        # Aggregate predictions
        total_pred = sum(predictions.values())
        total_pred.sum().backward()

        # Feature importance = gradient magnitude
        importance = x.grad.abs().mean(dim=0)
        return importance.detach().cpu().numpy()


def compute_class_weights(y, mask):
    """Compute class weights for imbalanced data."""
    valid_y = y[mask].numpy()
    if len(valid_y) == 0 or len(np.unique(valid_y)) < 2:
        return 1.0

    n_pos = (valid_y == 1).sum()
    n_neg = (valid_y == 0).sum()

    if n_pos == 0 or n_neg == 0:
        return 1.0

    weight = n_neg / n_pos
    return min(weight, 10.0)  # Cap at 10


def train_epoch(model, dataloader, optimizer, drug_columns, class_weights, device):
    """Train for one epoch."""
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

        # Multi-task loss
        loss = 0
        n_valid_tasks = 0

        for i, drug in enumerate(drug_columns):
            drug_key = f'drug_{i}'
            if drug_key in predictions and mask[drug].sum() > 0:
                pred = predictions[drug_key][mask[drug]]
                target = y[drug][mask[drug]]

                # Weighted BCE loss
                weight = class_weights.get(drug, 1.0)
                pos_weight = torch.tensor([weight]).to(device)
                criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

                # Since we already applied sigmoid, use BCE
                drug_loss = nn.functional.binary_cross_entropy(
                    pred, target, reduction='mean'
                )
                loss += drug_loss
                n_valid_tasks += 1

        if n_valid_tasks > 0:
            loss = loss / n_valid_tasks
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(model, dataloader, drug_columns, device):
    """Evaluate model performance."""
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

    # Compute metrics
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


def extract_lineage_specific_importance(model, dataset, device, n_samples=1000):
    """Extract feature importance per lineage."""
    model.eval()

    lineage_importance = {}
    lineage_names = dataset.lineage_encoder.classes_

    for lineage_idx, lineage_name in enumerate(lineage_names):
        # Get samples of this lineage
        lineage_mask = (dataset.lineages == lineage_idx).numpy()
        indices = np.where(lineage_mask)[0]

        if len(indices) < 10:
            continue

        # Sample if too many
        if len(indices) > n_samples:
            indices = np.random.choice(indices, n_samples, replace=False)

        # Compute importance
        X = dataset.X[indices].to(device)
        X.requires_grad_(True)
        lineage_tensor = torch.full((len(indices),), lineage_idx, dtype=torch.long).to(device)

        predictions, _ = model(X, lineage_tensor)
        total_pred = sum(predictions.values())
        total_pred.sum().backward()

        importance = X.grad.abs().mean(dim=0).detach().cpu().numpy()
        lineage_importance[lineage_name] = importance

    return lineage_importance


def classify_markers(lineage_importance, mutation_names, threshold_percentile=90):
    """
    Classify mutations as universal or lineage-specific.

    Universal: High importance across all lineages
    Lineage-specific: High importance in one lineage, low in others
    """
    lineages = list(lineage_importance.keys())
    n_mutations = len(mutation_names)

    # Stack importance matrices
    importance_matrix = np.stack([lineage_importance[l] for l in lineages])

    # Compute thresholds
    threshold = np.percentile(importance_matrix, threshold_percentile)

    # Classify each mutation
    classifications = []

    for i, mut_name in enumerate(mutation_names):
        mut_importance = importance_matrix[:, i]
        high_in = [l for j, l in enumerate(lineages) if mut_importance[j] > threshold]

        if len(high_in) == len(lineages):
            classification = 'Universal'
        elif len(high_in) == 1:
            classification = f'{high_in[0]}-specific'
        elif len(high_in) > 1:
            classification = 'Multi-lineage'
        else:
            classification = 'Low importance'

        classifications.append({
            'mutation': mut_name,
            'classification': classification,
            'importance_by_lineage': {l: float(mut_importance[j]) for j, l in enumerate(lineages)},
            'max_importance': float(mut_importance.max()),
            'mean_importance': float(mut_importance.mean())
        })

    return classifications


def main():
    print("=" * 70)
    print("Step 4: Multi-task Neural Network Training")
    print("=" * 70)

    config = load_config()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[0] Using device: {device}")
    if device.type == 'cuda':
        print(f"    GPU: {torch.cuda.get_device_name(0)}")

    # Paths
    features_dir = Path(config['paths']['features_dir'])
    processed_dir = Path(config['paths']['processed_dir'])
    models_dir = Path(config['paths']['models_dir'])
    results_dir = Path(config['paths']['results_dir'])

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\n[1] Loading data...")

    # Load CRyPTIC mutation matrix (main training data)
    print("  Loading CRyPTIC mutation matrix...")
    cryptic_matrix = pd.read_csv(features_dir / 'cryptic_mutation_matrix.csv', index_col=0)
    print(f"    Original shape: {cryptic_matrix.shape}")

    # Feature selection to reduce dimensionality
    print("\n  Feature selection...")

    # 1. Remove rare mutations (< 0.5% samples) and very common (> 95% samples)
    min_freq = 0.005
    max_freq = 0.95
    n_samples = len(cryptic_matrix)

    mutation_freq = cryptic_matrix.sum(axis=0) / n_samples
    freq_mask = (mutation_freq >= min_freq) & (mutation_freq <= max_freq)
    print(f"    Frequency filter ({min_freq*100:.1f}%-{max_freq*100:.0f}%): {freq_mask.sum()} features")

    # 2. Keep WHO-associated mutations
    who_annotations = pd.read_csv(features_dir / 'cryptic_mutation_annotations.csv')
    who_mutations = set(who_annotations[who_annotations['in_who_catalog']]['mutation_id'].tolist())
    who_mask = cryptic_matrix.columns.isin(who_mutations)
    print(f"    WHO catalog mutations: {who_mask.sum()} features")

    # 3. Keep high-variance mutations (top 10K by variance)
    mutation_var = cryptic_matrix.var(axis=0)
    variance_threshold = mutation_var.nlargest(10000).iloc[-1]
    var_mask = mutation_var >= variance_threshold
    print(f"    High variance (top 10K): {var_mask.sum()} features")

    # Combine: WHO mutations + (frequency filtered & high variance)
    final_mask = who_mask | (freq_mask & var_mask)
    selected_features = cryptic_matrix.columns[final_mask].tolist()
    cryptic_matrix = cryptic_matrix.loc[:, final_mask]
    print(f"    Final selected features: {cryptic_matrix.shape[1]}")

    # Save selected features for external validation (Step 5)
    with open(features_dir / 'selected_features.json', 'w') as f:
        json.dump({
            'features': selected_features,
            'n_features': len(selected_features),
            'selection_criteria': {
                'min_freq': min_freq,
                'max_freq': max_freq,
                'who_catalog': True,
                'top_variance': 10000
            }
        }, f, indent=2)
    print(f"    Saved: selected_features.json")

    # Load phenotypes and lineage
    cryptic_samples = pd.read_csv(processed_dir / 'cryptic_samples.csv')

    # Align samples
    common_samples = list(set(cryptic_matrix.index) & set(cryptic_samples['UNIQUEID'].astype(str)))
    print(f"    Common samples: {len(common_samples)}")

    cryptic_matrix = cryptic_matrix.loc[common_samples]
    cryptic_samples = cryptic_samples.set_index('UNIQUEID')
    cryptic_samples.index = cryptic_samples.index.astype(str)
    cryptic_samples = cryptic_samples.loc[common_samples]

    # Get phenotype columns
    drug_columns = [col for col in cryptic_samples.columns if col.endswith('_BINARY_PHENOTYPE')]
    drug_names = [col.replace('_BINARY_PHENOTYPE', '') for col in drug_columns]
    print(f"    Drugs: {drug_names}")

    # Prepare phenotype DataFrame
    phenotypes = cryptic_samples[drug_columns].copy()
    phenotypes.columns = drug_names

    # Get lineages
    lineages = cryptic_samples['Lineage']

    # Filter to main lineages
    main_lineages = config['lineages']['main_lineages']
    lineage_mask = lineages.isin(main_lineages)
    print(f"    Samples in main lineages: {lineage_mask.sum()}")

    cryptic_matrix = cryptic_matrix[lineage_mask]
    phenotypes = phenotypes[lineage_mask]
    lineages = lineages[lineage_mask]

    # Create dataset
    print("\n[2] Creating dataset...")
    dataset = TBResistanceDataset(cryptic_matrix, phenotypes, lineages, drug_names)
    print(f"    Samples: {len(dataset)}")
    print(f"    Mutations: {cryptic_matrix.shape[1]}")
    print(f"    Lineages: {dataset.n_lineages} - {list(dataset.lineage_encoder.classes_)}")

    # Compute class weights
    print("\n[3] Computing class weights...")
    class_weights = {}
    for drug in drug_names:
        if drug in dataset.y:
            weight = compute_class_weights(dataset.y[drug], dataset.masks[drug])
            class_weights[drug] = weight
            n_pos = (dataset.y[drug][dataset.masks[drug]] == 1).sum().item()
            n_neg = (dataset.y[drug][dataset.masks[drug]] == 0).sum().item()
            print(f"    {drug}: R={n_pos}, S={n_neg}, weight={weight:.2f}")

    # Cross-validation setup
    print("\n[4] Setting up cross-validation...")
    n_splits = config['evaluation']['cross_validation']['n_splits']
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config['random_seed'])

    # Use lineage for stratification
    stratify_labels = lineages.values

    # Training parameters
    batch_size = config['model']['training']['batch_size']
    lr = config['model']['training']['learning_rate']
    epochs = config['model']['training']['epochs']
    patience = config['model']['training']['early_stopping_patience']

    # Store results
    all_fold_metrics = []
    best_model_state = None
    best_avg_auroc = 0

    print(f"\n[5] Training {n_splits}-fold cross-validation...")
    print(f"    Batch size: {batch_size}, LR: {lr}, Max epochs: {epochs}")

    for fold, (train_idx, val_idx) in enumerate(skf.split(cryptic_matrix, stratify_labels)):
        print(f"\n  === Fold {fold + 1}/{n_splits} ===")

        # Create data loaders
        train_subset = torch.utils.data.Subset(dataset, train_idx)
        val_subset = torch.utils.data.Subset(dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        # Initialize model
        model = MultiTaskResistanceModel(
            n_mutations=cryptic_matrix.shape[1],
            n_lineages=dataset.n_lineages,
            n_drugs=len(drug_names),
            config=config
        ).to(device)

        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=config['model']['training']['weight_decay']
        )

        # Training loop
        best_val_auroc = 0
        patience_counter = 0

        for epoch in range(epochs):
            train_loss = train_epoch(model, train_loader, optimizer, drug_names, class_weights, device)
            val_metrics = evaluate(model, val_loader, drug_names, device)

            # Average AUROC across drugs
            valid_aurocs = [m['auroc'] for m in val_metrics.values() if m['auroc'] > 0.5]
            avg_auroc = np.mean(valid_aurocs) if valid_aurocs else 0.5

            if (epoch + 1) % 10 == 0:
                print(f"    Epoch {epoch + 1}: loss={train_loss:.4f}, val_auroc={avg_auroc:.4f}")

            # Early stopping
            if avg_auroc > best_val_auroc:
                best_val_auroc = avg_auroc
                patience_counter = 0
                if avg_auroc > best_avg_auroc:
                    best_avg_auroc = avg_auroc
                    best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch + 1}")
                    break

        # Final evaluation
        final_metrics = evaluate(model, val_loader, drug_names, device)
        all_fold_metrics.append(final_metrics)

        print(f"    Fold {fold + 1} results:")
        for drug, metrics in final_metrics.items():
            if metrics['auroc'] > 0.5:
                print(f"      {drug}: AUROC={metrics['auroc']:.3f}, AUPRC={metrics['auprc']:.3f}")

    # Save best model
    print("\n[6] Saving best model...")
    if best_model_state:
        torch.save(best_model_state, models_dir / 'best_multitask_model.pt')
        print(f"    Saved: best_multitask_model.pt (AUROC={best_avg_auroc:.4f})")

    # Aggregate results
    print("\n[7] Aggregating cross-validation results...")
    cv_results = {}
    for drug in drug_names:
        aurocs = [fold[drug]['auroc'] for fold in all_fold_metrics if drug in fold]
        auprcs = [fold[drug]['auprc'] for fold in all_fold_metrics if drug in fold]

        if aurocs:
            cv_results[drug] = {
                'auroc_mean': np.mean(aurocs),
                'auroc_std': np.std(aurocs),
                'auprc_mean': np.mean(auprcs),
                'auprc_std': np.std(auprcs)
            }

    print("\n  Cross-validation results (mean ± std):")
    for drug, results in sorted(cv_results.items(), key=lambda x: -x[1]['auroc_mean']):
        print(f"    {drug}: AUROC={results['auroc_mean']:.3f}±{results['auroc_std']:.3f}, "
              f"AUPRC={results['auprc_mean']:.3f}±{results['auprc_std']:.3f}")

    # Extract lineage-specific importance
    print("\n[8] Extracting lineage-specific feature importance...")
    if best_model_state:
        model.load_state_dict(best_model_state)
        model.to(device)

        lineage_importance = extract_lineage_specific_importance(model, dataset, device)

        # Classify markers
        mutation_names = cryptic_matrix.columns.tolist()
        marker_classifications = classify_markers(lineage_importance, mutation_names)

        # Save classifications
        with open(results_dir / 'marker_classifications.json', 'w') as f:
            json.dump(marker_classifications, f, indent=2)

        # Summary
        class_counts = {}
        for m in marker_classifications:
            c = m['classification']
            class_counts[c] = class_counts.get(c, 0) + 1

        print("    Marker classification summary:")
        for c, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"      {c}: {count}")

    # Save CV results
    with open(results_dir / 'cv_results.json', 'w') as f:
        json.dump(cv_results, f, indent=2, default=float)

    # Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"\n  Best model AUROC: {best_avg_auroc:.4f}")
    print(f"\n  Output files:")
    print(f"    - {models_dir / 'best_multitask_model.pt'}")
    print(f"    - {results_dir / 'cv_results.json'}")
    print(f"    - {results_dir / 'marker_classifications.json'}")
    print("\n  Next steps:")
    print("    1. Step 5: Korean L2 external validation")


if __name__ == "__main__":
    main()
