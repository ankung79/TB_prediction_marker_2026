# Lineage-Constrained Multi-task Learning for Tuberculosis Drug Resistance Prediction

A deep learning framework for predicting antimicrobial resistance in *Mycobacterium tuberculosis* using whole-genome sequencing data with phylogenetic lineage constraints.

## Overview

This project implements a multi-task neural network that:
- Predicts resistance to **13 anti-TB drugs** simultaneously
- Incorporates M. tuberculosis **phylogenetic lineage information** (L1-L4) via learned embeddings
- Identifies **universal vs lineage-specific** resistance markers
- Validates predictions across diverse geographic cohorts

### Key Features

- **Multi-task Learning**: Shared representation learning across 13 drugs improves prediction for rare phenotypes
- **Lineage Conditioning**: Embedding-based lineage integration captures lineage-specific resistance patterns
- **Cross-cohort Validation**: Models trained on CRyPTIC consortium data validated on Korean L2-dominant cohort
- **RNA-seq Validation**: DNA-based markers validated using blood transcriptome data

## Architecture

```
Input: Mutation Features (binary) + Lineage Index
                    │
                    ▼
         ┌─────────────────────┐
         │  Lineage Embedding  │ (n_lineages × 16)
         └─────────────────────┘
                    │
                    ▼ (concatenate)
         ┌─────────────────────┐
         │   Shared Encoder    │
         │  [512 → 256 → 128]  │
         │  BatchNorm + ReLU   │
         │  Dropout(0.3)       │
         └─────────────────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   ┌─────────┐ ┌─────────┐ ┌─────────┐
   │Drug Head│ │Drug Head│ │Drug Head│  × 13 drugs
   │[128→64→1]│ │[128→64→1]│ │[128→64→1]│
   └─────────┘ └─────────┘ └─────────┘
        │           │           │
        ▼           ▼           ▼
     Sigmoid     Sigmoid     Sigmoid
```

## Installation

### Requirements
- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/HuNBiome/TB_prediction_marker_2026.git
cd tb-resistance-mtl

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Pipeline Execution

Run the scripts sequentially from the project root:

```bash
# Step 1: Data Preparation
# Load clinical metadata, match with VCF files
python lineage_mtl/scripts/step1_prepare_data.py

# Step 2: Lineage Analysis
# Analyze lineage distribution, create stratified CV folds
python lineage_mtl/scripts/step2_lineage_analysis.py

# Step 3: Feature Extraction
# Parse VCFs, create mutation matrices
python lineage_mtl/scripts/step3_extract_features.py

# Step 4: Model Training (GPU recommended)
# Train multi-task neural network with 5-fold CV
python lineage_mtl/scripts/step4_train_model.py

# Step 5: External Validation
# Validate on independent cohort
python lineage_mtl/scripts/step5_external_validation.py

# Step 6: RNA-seq Validation (optional)
# Validate DNA markers using transcriptome data
python lineage_mtl/scripts/step6_rnaseq_validation.py
```

### Generate Figures

```bash
# Main publication figures
python lineage_mtl/scripts/generate_paper_figures.py

# RNA-seq validation figures
python lineage_mtl/scripts/generate_rnaseq_figures.py

# Supplementary figures
python lineage_mtl/scripts/generate_supplementary_figures.py
```

## Data Structure

```
tb-resistance-mtl/
├── lineage_mtl/
│   ├── config/
│   │   └── config.yaml          # All hyperparameters and paths
│   ├── scripts/
│   │   ├── step1_prepare_data.py
│   │   ├── step2_lineage_analysis.py
│   │   ├── step3_extract_features.py
│   │   ├── step4_train_model.py
│   │   ├── step5_external_validation.py
│   │   ├── step6_rnaseq_validation.py
│   │   └── generate_*.py
│   ├── data/
│   │   ├── processed/           # Cleaned sample metadata
│   │   └── features/            # Mutation matrices
│   ├── models/                  # Saved PyTorch models
│   └── results/
│       ├── figures/             # Generated plots
│       ├── tables/              # Result tables
│       └── lineage_analysis/    # CV folds, markers
├── source_data/                 # Raw data (not tracked)
│   ├── cryptic_data/            # CRyPTIC consortium VCFs
│   ├── domestic_data_WGS/       # Korean cohort VCFs
│   └── clinical_data.xlsx       # Phenotype data
└── docs/                        # Documentation
```

## Configuration

Edit `lineage_mtl/config/config.yaml` to customize:

```yaml
# Key hyperparameters
model:
  encoder:
    hidden_dims: [512, 256, 128]
    dropout: 0.3
  lineage_conditioning:
    embedding_dim: 16
  training:
    batch_size: 128
    learning_rate: 0.001
    epochs: 100
    early_stopping_patience: 10

# Drug list (13 drugs)
drugs:
  all_drugs: [RIF, INH, EMB, PZA, ETH, LEV, MXF, AMI, KAN, BDQ, CFZ, DLM, LZD]
```

## Outputs

Key output files after running the pipeline:

| File | Description |
|------|-------------|
| `models/best_multitask_model.pt` | Trained PyTorch model |
| `data/features/selected_features.json` | Selected mutation features |
| `results/cv_results.json` | Cross-validation metrics |
| `results/marker_classifications.json` | Universal vs lineage-specific markers |
| `results/korean_validation_results.json` | External validation results |

## Drugs Supported

| Category | Drugs |
|----------|-------|
| First-line | Rifampicin (RIF), Isoniazid (INH), Ethambutol (EMB), Pyrazinamide (PZA) |
| Fluoroquinolones | Levofloxacin (LEV), Moxifloxacin (MXF) |
| Aminoglycosides | Amikacin (AMI), Kanamycin (KAN) |
| New drugs | Bedaquiline (BDQ), Clofazimine (CFZ), Delamanid (DLM), Linezolid (LZD) |
| Other | Ethionamide (ETH) |

## Citation

If you use this code in your research, please cite:

```bibtex
@article{tb_resistance_mtl_2024,
  title={Lineage-Constrained Multi-task Learning for Tuberculosis Drug Resistance Prediction},
  author={Kung Ahn_Tb_2026},
  journal={Journal Name},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [CRyPTIC Consortium](https://www.crypticproject.org/) for the multi-drug resistance phenotype data
- WHO TB drug resistance mutation catalog
