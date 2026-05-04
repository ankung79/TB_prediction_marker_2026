# Data Format Specification

This document describes the expected data formats for input files.

## Input Data Requirements

### 1. VCF Files (Variant Call Format)

VCF files should be annotated with [SnpEff](https://pcingola.github.io/SnpEff/) using the M. tuberculosis H37Rv reference genome.

**Expected format:**
- VCF version 4.1 or later
- SnpEff ANN field in INFO column
- Supported: both `.vcf` and `.vcf.gz` formats

**Example VCF entry:**
```
NC_000962.3  761155  .  C  T  200  PASS  ANN=T|missense_variant|MODERATE|rpoB|Rv0667|transcript|Rv0667|protein_coding|1/1|c.1349C>T|p.Ser450Leu||
```

### 2. Phenotype Data (CSV/Excel)

**Required columns:**
| Column | Description | Values |
|--------|-------------|--------|
| sample_id | Unique sample identifier | String |
| RIF | Rifampicin resistance | S, R, I, or U |
| INH | Isoniazid resistance | S, R, I, or U |
| EMB | Ethambutol resistance | S, R, I, or U |
| ... | Other drug phenotypes | S, R, I, or U |
| lineage | M. tuberculosis lineage | L1, L2, L3, L4, etc. |

**Phenotype encoding:**
- `S` = Susceptible (encoded as 0)
- `R` = Resistant (encoded as 1)
- `I` = Intermediate (encoded as 0)
- `U` = Unknown (excluded from training)

### 3. Lineage Data (CSV)

**Required columns:**
| Column | Description |
|--------|-------------|
| sample_id | Unique sample identifier |
| lineage | Lineage assignment (e.g., "Lineage 2", "L2.2.1") |
| confidence | Optional confidence score |

### 4. WHO Mutation Catalog (CSV)

The [WHO catalog of mutations](https://www.who.int/publications/i/item/9789240028173) for drug resistance prediction.

**Required columns:**
| Column | Description |
|--------|-------------|
| gene | Gene name (e.g., rpoB, katG) |
| mutation | Mutation notation (e.g., S450L) |
| drug | Associated drug |
| confidence | WHO confidence grading |

## Output Data Formats

### Mutation Matrix (CSV)

Binary matrix where rows are samples and columns are mutations.

```
sample_id,rpoB_S450L,katG_S315T,inhA_-15C>T,...
sample_001,1,0,1,...
sample_002,0,1,0,...
```

### CV Results (JSON)

```json
{
  "drug_metrics": {
    "RIF": {
      "auroc": {"mean": 0.95, "std": 0.02},
      "auprc": {"mean": 0.88, "std": 0.03},
      ...
    }
  },
  "overall_metrics": {...},
  "fold_results": [...]
}
```

### Marker Classifications (JSON)

```json
{
  "universal_markers": [
    {"mutation": "rpoB_S450L", "drugs": ["RIF"], "importance": 0.95}
  ],
  "lineage_specific": {
    "L2": [
      {"mutation": "katG_S315T", "drugs": ["INH"], "importance": 0.82}
    ]
  }
}
```

## Directory Structure

```
source_data/
├── cryptic_data/
│   ├── annotated_vcfs/           # SnpEff annotated VCF files
│   │   ├── sample_001.vcf.gz
│   │   └── ...
│   ├── CRyPTIC_reuse_table.csv   # Phenotype data
│   └── MYKROBE_LINEAGE.csv       # Lineage assignments
├── domestic_data_WGS/            # Local cohort VCF files
├── clinical_data.xlsx            # Clinical metadata
├── WHO.csv                       # WHO mutation catalog
└── H37Rv.fasta                   # Reference genome
```

## Data Preprocessing Notes

1. **VCF Quality Filtering:**
   - Minimum quality score: 30 (configurable in config.yaml)
   - Minimum depth: 10
   - Only PASS variants included

2. **Functional Effects:**
   - Included: missense_variant, frameshift_variant, stop_gained, stop_lost, start_lost, inframe_insertion, inframe_deletion
   - Excluded: synonymous_variant, intergenic_region, upstream/downstream variants

3. **Lineage Mapping:**
   - Sub-lineages (e.g., L2.2.1, L4.3) are mapped to main lineages (L2, L4)
   - Samples with "Mixed" or "Unknown" lineages can be handled separately

## Example Data

Example data files can be generated using the scripts in `examples/` directory (if available) or downloaded from the CRyPTIC consortium data release.
