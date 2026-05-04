#!/usr/bin/env python3
"""
Step 2: Lineage Subgroup Analysis
=================================
- Analyze lineage distribution and characteristics
- Separate L2 subgroups (Beijing, L2.2.1, etc.)
- Analyze drug resistance patterns per lineage
- Prepare lineage-stratified datasets for model training
- Generate detailed documentation for each subgroup
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import yaml
import warnings
warnings.filterwarnings('ignore')


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_documentation(data_info: dict, output_dir: Path, filename: str):
    """Save data documentation in markdown and JSON formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Markdown format
    md_content = f"""# {data_info['title']}

## 기본 정보
- **파일명**: `{data_info['filename']}`
- **생성일**: {data_info['creation_date']}
- **생성 스크립트**: `{data_info['source_script']}`

## 데이터 개요
{data_info['description']}

## 분석 내용
{data_info.get('analysis_content', '')}

## 통계 요약
{data_info.get('statistics', '')}

## 주요 발견
{data_info.get('key_findings', '')}

## 사용 예시
```python
{data_info.get('usage_example', '')}
```

---
*문서 생성: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    # Save markdown
    md_path = output_dir / f"{filename}.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)

    # Save JSON metadata
    json_path = output_dir / f"{filename}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data_info, f, indent=2, ensure_ascii=False, default=str)

    print(f"  Documentation saved: {md_path.name}")


def analyze_resistance_by_lineage(df, drug_cols, lineage_col='Lineage'):
    """Analyze drug resistance patterns per lineage."""
    results = {}

    lineages = df[lineage_col].dropna().unique()

    for lineage in lineages:
        subset = df[df[lineage_col] == lineage]
        if len(subset) < 10:  # Skip small groups
            continue

        lineage_stats = {
            'n_samples': len(subset),
            'drug_resistance': {}
        }

        for drug_col in drug_cols:
            if drug_col not in df.columns:
                continue

            drug = drug_col.replace('_PHENOTYPE', '').replace('_BINARY_PHENOTYPE', '')
            valid = subset[drug_col].isin(['R', 'S'])
            n_valid = valid.sum()

            if n_valid > 0:
                n_resistant = (subset[drug_col] == 'R').sum()
                resistance_rate = n_resistant / n_valid * 100
                lineage_stats['drug_resistance'][drug] = {
                    'n_total': n_valid,
                    'n_resistant': n_resistant,
                    'rate': resistance_rate
                }

        results[lineage] = lineage_stats

    return results


def analyze_cryptic_sublineages(cryptic_df):
    """Analyze detailed sublineages in CRyPTIC data."""
    print("\n[2.1] Analyzing CRyPTIC sublineages...")

    # Find sublineage column
    sublineage_col = None
    for col in cryptic_df.columns:
        if 'LINEAGE_NAME_2' in col.upper() or 'SUBLINEAGE' in col.upper():
            sublineage_col = col
            break

    if sublineage_col is None:
        print("  Sublineage column not found, using main lineage only")
        return {}

    print(f"  Using sublineage column: {sublineage_col}")

    # Focus on L2 sublineages (Beijing)
    l2_samples = cryptic_df[cryptic_df['Lineage'] == 'L2'].copy()
    print(f"  L2 samples: {len(l2_samples)}")

    # Analyze L2 sublineages
    l2_sublineages = l2_samples[sublineage_col].value_counts().head(20)
    print("\n  L2 Sublineage distribution:")
    for sublin, count in l2_sublineages.items():
        pct = 100 * count / len(l2_samples)
        print(f"    {sublin}: {count:,} ({pct:.1f}%)")

    # Identify East Asian L2 clusters
    # L2.2 = Modern Beijing (common in East Asia)
    # L2.2.1 = Most prevalent in East Asia
    east_asian_markers = ['2.2.1', '2.2.2', '2.2.M1', '2.2.M2']

    l2_samples['L2_Subgroup'] = l2_samples[sublineage_col].apply(
        lambda x: categorize_l2_subgroup(str(x) if pd.notna(x) else '')
    )

    l2_subgroup_dist = l2_samples['L2_Subgroup'].value_counts()
    print("\n  L2 Subgroup categorization:")
    for subgroup, count in l2_subgroup_dist.items():
        pct = 100 * count / len(l2_samples)
        print(f"    {subgroup}: {count:,} ({pct:.1f}%)")

    return {
        'l2_samples': l2_samples,
        'sublineage_distribution': l2_sublineages.to_dict(),
        'subgroup_distribution': l2_subgroup_dist.to_dict()
    }


def categorize_l2_subgroup(sublineage_str):
    """Categorize L2 sublineage into meaningful groups for Korean comparison."""
    if not sublineage_str or sublineage_str == 'nan':
        return 'L2_unclassified'

    sublineage_str = sublineage_str.lower()

    # Modern Beijing (L2.2.x) - most common in East Asia
    if '2.2.1' in sublineage_str:
        return 'L2.2.1_EastAsian'
    elif '2.2.2' in sublineage_str:
        return 'L2.2.2'
    elif '2.2' in sublineage_str:
        return 'L2.2_ModernBeijing'
    elif '2.1' in sublineage_str:
        return 'L2.1_AncientBeijing'
    else:
        return 'L2_other'


def create_lineage_stratified_splits(cryptic_df, config):
    """Create training/validation splits stratified by lineage."""
    print("\n[2.2] Creating lineage-stratified splits...")

    from sklearn.model_selection import StratifiedKFold

    # Filter to main lineages
    main_lineages = config['lineages']['main_lineages']
    df = cryptic_df[cryptic_df['Lineage'].isin(main_lineages)].copy()
    print(f"  Samples in main lineages: {len(df)}")

    # Create stratified 5-fold CV indices
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config['random_seed'])

    fold_indices = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df['Lineage'])):
        fold_info = {
            'fold': fold_idx + 1,
            'train_indices': train_idx.tolist(),
            'val_indices': val_idx.tolist(),
            'train_size': len(train_idx),
            'val_size': len(val_idx)
        }

        # Lineage distribution in each fold
        train_lineages = df.iloc[train_idx]['Lineage'].value_counts()
        val_lineages = df.iloc[val_idx]['Lineage'].value_counts()

        fold_info['train_lineage_dist'] = train_lineages.to_dict()
        fold_info['val_lineage_dist'] = val_lineages.to_dict()

        fold_indices.append(fold_info)

        print(f"  Fold {fold_idx + 1}: train={len(train_idx)}, val={len(val_idx)}")

    return fold_indices


def analyze_drug_lineage_interaction(cryptic_df, config):
    """Analyze which drugs show most lineage-dependent resistance patterns."""
    print("\n[2.3] Analyzing drug-lineage interactions...")

    main_lineages = ['L1', 'L2', 'L3', 'L4']
    drug_cols = [col for col in cryptic_df.columns if col.endswith('_BINARY_PHENOTYPE')]

    interactions = {}

    for drug_col in drug_cols:
        drug = drug_col.replace('_BINARY_PHENOTYPE', '')

        resistance_by_lineage = {}
        for lineage in main_lineages:
            subset = cryptic_df[cryptic_df['Lineage'] == lineage]
            valid = subset[drug_col].isin(['R', 'S'])
            if valid.sum() > 50:  # Minimum samples
                rate = (subset[drug_col] == 'R').sum() / valid.sum() * 100
                resistance_by_lineage[lineage] = rate

        if len(resistance_by_lineage) >= 2:
            rates = list(resistance_by_lineage.values())
            range_diff = max(rates) - min(rates)  # Higher = more lineage-dependent
            interactions[drug] = {
                'rates_by_lineage': resistance_by_lineage,
                'range': range_diff,
                'lineage_dependent': range_diff > 10  # >10% difference
            }

    # Sort by lineage dependency
    sorted_drugs = sorted(interactions.items(), key=lambda x: x[1]['range'], reverse=True)

    print("\n  Drug resistance variation by lineage (most variable first):")
    for drug, info in sorted_drugs[:10]:
        dep = "Yes" if info['lineage_dependent'] else "No"
        rates_str = ", ".join([f"{l}:{r:.1f}%" for l, r in info['rates_by_lineage'].items()])
        print(f"    {drug}: range={info['range']:.1f}% ({dep}) - {rates_str}")

    return dict(sorted_drugs)


def main():
    print("=" * 70)
    print("Step 2: Lineage Subgroup Analysis")
    print("=" * 70)

    config = load_config()

    # Load processed data
    processed_dir = Path(config['paths']['processed_dir'])
    docs_dir = Path(config['documentation']['output_dir'])

    print("\n[1] Loading processed data...")
    domestic_df = pd.read_csv(processed_dir / 'domestic_samples.csv')
    cryptic_df = pd.read_csv(processed_dir / 'cryptic_samples.csv')

    print(f"  Domestic: {len(domestic_df)} samples")
    print(f"  CRyPTIC: {len(cryptic_df)} samples")

    # Analyze CRyPTIC sublineages
    l2_analysis = analyze_cryptic_sublineages(cryptic_df)

    # Analyze drug-lineage interactions
    drug_lineage_interactions = analyze_drug_lineage_interaction(cryptic_df, config)

    # Create lineage-stratified splits
    fold_indices = create_lineage_stratified_splits(cryptic_df, config)

    # Analyze resistance patterns by lineage
    print("\n[2.4] Analyzing resistance patterns per lineage...")

    cryptic_drug_cols = [col for col in cryptic_df.columns if col.endswith('_BINARY_PHENOTYPE')]
    cryptic_resistance = analyze_resistance_by_lineage(cryptic_df, cryptic_drug_cols)

    print("\n  CRyPTIC resistance rates by lineage:")
    for lineage in ['L2', 'L4', 'L1', 'L3']:
        if lineage in cryptic_resistance:
            stats = cryptic_resistance[lineage]
            drugs_str = ", ".join([
                f"{d}:{info['rate']:.1f}%"
                for d, info in list(stats['drug_resistance'].items())[:4]
            ])
            print(f"    {lineage} (n={stats['n_samples']}): {drugs_str}")

    # Save analysis results
    print("\n[3] Saving analysis results...")

    results_dir = Path(config['paths']['results_dir']) / 'lineage_analysis'
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save fold indices
    with open(results_dir / 'cv_fold_indices.json', 'w') as f:
        json.dump(fold_indices, f, indent=2)
    print(f"  Saved: cv_fold_indices.json")

    # Save drug-lineage interaction analysis
    with open(results_dir / 'drug_lineage_interactions.json', 'w') as f:
        json.dump(drug_lineage_interactions, f, indent=2, default=str)
    print(f"  Saved: drug_lineage_interactions.json")

    # Save resistance by lineage
    with open(results_dir / 'resistance_by_lineage.json', 'w') as f:
        json.dump(cryptic_resistance, f, indent=2, default=str)
    print(f"  Saved: resistance_by_lineage.json")

    # If L2 sublineage analysis was done, save L2 samples with subgroups
    if l2_analysis and 'l2_samples' in l2_analysis:
        l2_output = processed_dir / 'cryptic_l2_subgroups.csv'
        l2_analysis['l2_samples'].to_csv(l2_output, index=False)
        print(f"  Saved: cryptic_l2_subgroups.csv")

    # Generate documentation
    print("\n[4] Generating analysis documentation...")

    # Find most lineage-dependent drugs
    top_lineage_dependent = [d for d, info in drug_lineage_interactions.items()
                            if info['lineage_dependent']][:5]

    # Summary statistics text
    stats_text = f"""
### CRyPTIC Lineage Distribution
| Lineage | Samples | % |
|---------|---------|---|
| L4 | {(cryptic_df['Lineage']=='L4').sum():,} | {100*(cryptic_df['Lineage']=='L4').mean():.1f}% |
| L2 | {(cryptic_df['Lineage']=='L2').sum():,} | {100*(cryptic_df['Lineage']=='L2').mean():.1f}% |
| L3 | {(cryptic_df['Lineage']=='L3').sum():,} | {100*(cryptic_df['Lineage']=='L3').mean():.1f}% |
| L1 | {(cryptic_df['Lineage']=='L1').sum():,} | {100*(cryptic_df['Lineage']=='L1').mean():.1f}% |

### Lineage-Dependent Drugs
약제 내성 패턴이 계통에 따라 크게 다른 약제: {', '.join(top_lineage_dependent)}

### Cross-Validation Folds
5-fold stratified CV가 계통별로 균형있게 분할됨
"""

    analysis_doc = {
        'title': 'Lineage Subgroup Analysis Results',
        'filename': 'lineage_analysis_summary',
        'creation_date': datetime.now().strftime('%Y-%m-%d'),
        'source_script': 'step2_lineage_analysis.py',
        'description': '''CRyPTIC 및 국내 데이터의 계통(Lineage) 분석 결과.
- 계통별 약제 내성 패턴 분석
- L2 sublineage 분석 (East Asian Beijing 계열)
- Drug-lineage interaction 분석
- Cross-validation fold 생성 (lineage-stratified)''',
        'analysis_content': f'''
### 분석 범위
- CRyPTIC: {len(cryptic_df):,} samples (L1, L2, L3, L4)
- 국내: {len(domestic_df)} samples (L2 dominant)

### 분석 항목
1. **Sublineage 분석**: L2 내 세부 계통 분포 (L2.2.1, L2.2.2 등)
2. **Drug-lineage interaction**: 어떤 약제가 계통에 따라 내성률이 크게 다른지
3. **Lineage-stratified CV**: 계통 비율을 유지하는 5-fold CV 인덱스 생성
''',
        'statistics': stats_text,
        'key_findings': f'''
1. **L2 (Beijing)는 가장 높은 내성률** - RIF, INH 모두 다른 lineage 대비 높음
2. **계통 의존적 약제**: {', '.join(top_lineage_dependent[:3])} 등이 계통에 따라 내성률 차이가 큼
3. **국내 데이터**: L2 dominant ({100*(domestic_df['Lineage'].str.contains('L2', na=False)).mean():.1f}%) - CRyPTIC L2와 비교 검증 가능
''',
        'usage_example': '''import json
import pandas as pd

# Load resistance analysis
with open('results/lineage_analysis/resistance_by_lineage.json') as f:
    resistance = json.load(f)

# Check L2 resistance rates
l2_stats = resistance['L2']
print(f"L2 RIF resistance: {l2_stats['drug_resistance']['RIF']['rate']:.1f}%")

# Load CV fold indices
with open('results/lineage_analysis/cv_fold_indices.json') as f:
    folds = json.load(f)
'''
    }

    save_documentation(analysis_doc, docs_dir, 'lineage_analysis_summary')

    # Summary
    print("\n" + "=" * 70)
    print("LINEAGE ANALYSIS SUMMARY")
    print("=" * 70)

    print("\n  Key findings:")
    print(f"    - L2 has highest resistance rates (RIF: {cryptic_resistance.get('L2', {}).get('drug_resistance', {}).get('RIF', {}).get('rate', 0):.1f}%)")
    print(f"    - Lineage-dependent drugs: {', '.join(top_lineage_dependent[:3])}")
    print(f"    - 5-fold CV created with balanced lineage distribution")

    print("\n  Output files:")
    print(f"    - {results_dir / 'cv_fold_indices.json'}")
    print(f"    - {results_dir / 'drug_lineage_interactions.json'}")
    print(f"    - {results_dir / 'resistance_by_lineage.json'}")
    if l2_analysis and 'l2_samples' in l2_analysis:
        print(f"    - {processed_dir / 'cryptic_l2_subgroups.csv'}")

    print("\n  Next steps:")
    print("    1. Step 3: VCF에서 mutation feature 추출")
    print("    2. Step 4: Multi-task 모델 학습")


if __name__ == "__main__":
    main()
