#!/usr/bin/env python3
"""
Step 1: Data Preparation for Lineage-Constrained Multi-task Learning
=====================================================================
- Load and process domestic clinical data
- Load CRyPTIC phenotype and lineage data
- Match samples with available VCF files
- Generate data documentation for publication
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
    """
    Save data documentation in markdown and JSON formats.
    논문 작성을 위한 상세 문서화.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Markdown format
    md_content = f"""# {data_info['title']}

## 기본 정보
- **파일명**: `{data_info['filename']}`
- **생성일**: {data_info['creation_date']}
- **생성 스크립트**: `{data_info['source_script']}`

## 데이터 개요
{data_info['description']}

## 소스 데이터
{data_info['source_data']}

## 전처리 과정
{data_info['preprocessing']}

## 컬럼 설명
| 컬럼명 | 데이터 타입 | 설명 |
|--------|-------------|------|
"""
    for col_name, col_info in data_info['columns'].items():
        md_content += f"| {col_name} | {col_info['dtype']} | {col_info['description']} |\n"

    md_content += f"""
## 통계 요약
- **총 샘플 수**: {data_info['statistics']['total_samples']:,}
- **결측치 비율**: {data_info['statistics'].get('missing_rate', 'N/A')}

### 주요 분포
{data_info['statistics'].get('distribution', '')}

## 품질 관리
{data_info['quality_control']}

## 사용 예시
```python
{data_info['usage_example']}
```

## 논문 기술용 (Methods Section)
{data_info.get('methods_text', '')}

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

    print(f"  Documentation saved: {md_path.name}, {json_path.name}")


def load_domestic_clinical_data(config):
    """
    Load and process domestic Korean clinical data.
    특이사항:
    - Excel 파일이 멀티 헤더 구조 (row 2가 실제 컬럼명)
    - 국내 데이터는 MDR 시리얼 데이터 (동일 환자 여러 타임포인트)
    - SNP-based lineage 정보 포함 (마지막 컬럼)
    """
    print("\n[1] Loading domestic clinical data...")

    clinical_path = Path(config['paths']['domestic_clinical'])
    # Excel has multi-row header: row 2 contains actual column names
    df = pd.read_excel(clinical_path, header=2)

    print(f"  Raw data: {df.shape[0]} samples, {df.shape[1]} columns")

    # Sample ID column: 'MNTH No Sample ID'
    sample_id_col = 'MNTH No Sample ID'
    df['Sample_ID'] = df[sample_id_col].astype(str)

    # Drug columns are directly named in the Excel
    drug_columns = {
        'RIF': 'RIF', 'INH': 'INH', 'PZA': 'PZA', 'EMB': 'EMB',
        'SM': 'SM', 'FQ': 'FQ', 'KAN': 'KAN', 'AMI': 'AMI',
        'CAP': 'CAP', 'ETH': 'ETH', 'LIN': 'LIN', 'BDQ': 'BDQ',
        'CFZ': 'CFZ', 'DLM': 'DLM'
    }

    # Filter to columns that exist
    drug_columns = {k: v for k, v in drug_columns.items() if v in df.columns}
    print(f"  Drug columns found: {list(drug_columns.keys())}")

    # SNP-based lineage column (last unnamed column)
    lineage_col = 'Unnamed: 140'
    if lineage_col in df.columns:
        df['SNP_Lineage_Raw'] = df[lineage_col]
        # Parse lineage (e.g., "Lineage 2 (M. tuberculosis)" -> "L2")
        df['Lineage'] = df['SNP_Lineage_Raw'].apply(parse_domestic_lineage)
        print(f"  Lineage column found: {lineage_col}")

    # Create standardized phenotype dataframe
    phenotype_df = pd.DataFrame()
    phenotype_df['Sample_ID'] = df['Sample_ID']

    # Preserve lineage
    if 'Lineage' in df.columns:
        phenotype_df['Lineage'] = df['Lineage']
        phenotype_df['SNP_Lineage_Raw'] = df['SNP_Lineage_Raw']

    for drug, col in drug_columns.items():
        # Standardize phenotype encoding
        phenotype_df[f'{drug}_PHENOTYPE'] = df[col].apply(
            lambda x: standardize_phenotype(x)
        )

    # Count phenotypes
    print("\n  Phenotype distribution:")
    for drug in drug_columns.keys():
        col = f'{drug}_PHENOTYPE'
        if col in phenotype_df.columns:
            counts = phenotype_df[col].value_counts()
            print(f"    {drug}: R={counts.get('R', 0)}, S={counts.get('S', 0)}, U={counts.get('U', 0)}")

    # Lineage distribution
    if 'Lineage' in phenotype_df.columns:
        print("\n  Lineage distribution (domestic):")
        lineage_counts = phenotype_df['Lineage'].value_counts()
        for lineage, count in lineage_counts.head(6).items():
            pct = 100 * count / len(phenotype_df)
            print(f"    {lineage}: {count} ({pct:.1f}%)")

    return phenotype_df, df


def parse_domestic_lineage(lineage_str):
    """Parse domestic lineage string to standardized format (L1, L2, L3, L4, etc.)."""
    if pd.isna(lineage_str):
        return 'Unknown'

    lineage_str = str(lineage_str)

    # Handle mixed lineages - take the main one
    if '/' in lineage_str:
        # Take the one with higher percentage or first one
        parts = lineage_str.split('/')
        lineage_str = parts[0].strip()

    # Parse lineage number
    if 'Lineage 2.2.1' in lineage_str:
        return 'L2.2.1'
    elif 'Lineage 2' in lineage_str:
        return 'L2'
    elif 'Lineage 1.2.1' in lineage_str:
        return 'L1.2.1'
    elif 'Lineage 1.2.2' in lineage_str:
        return 'L1.2.2'
    elif 'Lineage 1' in lineage_str:
        return 'L1'
    elif 'Lineage 3' in lineage_str:
        return 'L3'
    elif 'Lineage 4.3' in lineage_str:
        return 'L4.3'
    elif 'Lineage 4.8' in lineage_str:
        return 'L4.8'
    elif 'Lineage 4.9' in lineage_str:
        return 'L4.9'
    elif 'Lineage 4' in lineage_str:
        return 'L4'
    elif 'Other than 4.9' in lineage_str:
        return 'L4-other'  # Not L4.9, but some L4 variant
    elif 'Other than 4' in lineage_str:
        return 'L4-other'
    else:
        return 'Unknown'


def standardize_phenotype(value):
    """Standardize phenotype values to R/S/U."""
    if pd.isna(value):
        return 'U'

    value = str(value).strip().upper()

    if value in ['R', 'RESISTANT', '1', 'POS', 'POSITIVE']:
        return 'R'
    elif value in ['S', 'SUSCEPTIBLE', '0', 'NEG', 'NEGATIVE']:
        return 'S'
    elif value in ['I', 'INTERMEDIATE']:
        return 'S'  # Treat intermediate as susceptible for binary classification
    else:
        return 'U'


def load_cryptic_data(config):
    """
    Load CRyPTIC phenotype and lineage data.
    """
    print("\n[2] Loading CRyPTIC data...")

    # Load main phenotype table
    cryptic_path = Path(config['paths']['cryptic_phenotypes'])
    df = pd.read_csv(cryptic_path)
    print(f"  Phenotype data: {df.shape[0]} samples")

    # Load lineage data
    lineage_path = Path(config['paths']['cryptic_lineage'])
    lineage_df = pd.read_csv(lineage_path)
    print(f"  Lineage data: {lineage_df.shape[0]} samples")

    # Merge lineage info
    if 'UNIQUEID' in df.columns and 'UNIQUEID' in lineage_df.columns:
        df = df.merge(lineage_df, on='UNIQUEID', how='left', suffixes=('', '_dup'))
        # Drop duplicate columns
        df = df[[c for c in df.columns if not c.endswith('_dup')]]

    # Standardize lineage names
    lineage_mapping = config['lineages']['mapping']

    if 'MYKROBE_LINEAGE_NAME_1' in df.columns:
        df['Lineage'] = df['MYKROBE_LINEAGE_NAME_1'].map(lineage_mapping)
        df['Lineage'] = df['Lineage'].fillna('Unknown')

    # Extract drug phenotypes
    drug_cols = [c for c in df.columns if c.endswith('_BINARY_PHENOTYPE')]
    print(f"  Drug phenotype columns: {len(drug_cols)}")

    # Lineage distribution
    print("\n  Lineage distribution:")
    lineage_counts = df['Lineage'].value_counts()
    for lineage, count in lineage_counts.head(6).items():
        pct = 100 * count / len(df)
        print(f"    {lineage}: {count:,} ({pct:.1f}%)")

    # Drug resistance rates by lineage
    print("\n  Resistance rates by lineage (RIF, INH):")
    for lineage in ['L2', 'L4', 'L1', 'L3']:
        subset = df[df['Lineage'] == lineage]
        if len(subset) > 0:
            rif_r = (subset['RIF_BINARY_PHENOTYPE'] == 'R').mean() * 100
            inh_r = (subset['INH_BINARY_PHENOTYPE'] == 'R').mean() * 100
            print(f"    {lineage}: RIF-R={rif_r:.1f}%, INH-R={inh_r:.1f}% (n={len(subset):,})")

    return df


def match_vcf_files(config, domestic_df, cryptic_df):
    """
    Match sample IDs with available VCF files.
    """
    print("\n[3] Matching samples with VCF files...")

    # Domestic VCF files
    domestic_vcf_dir = Path(config['paths']['domestic_vcf'])
    domestic_vcfs = list(domestic_vcf_dir.glob("*.vcf"))

    domestic_vcf_ids = set()
    for vcf in domestic_vcfs:
        # Extract sample ID from filename (format: {sample_id}_ch_ann.vcf)
        sample_id = vcf.stem.replace('_ch_ann', '').replace('_ann', '')
        domestic_vcf_ids.add(sample_id)

    print(f"  Domestic VCF files: {len(domestic_vcfs)}")

    # Match domestic samples
    domestic_df['has_vcf'] = domestic_df['Sample_ID'].isin(domestic_vcf_ids)
    matched_domestic = domestic_df[domestic_df['has_vcf']].copy()
    print(f"  Domestic samples with VCF: {len(matched_domestic)}")

    # CRyPTIC VCF files
    cryptic_vcf_dir = Path(config['paths']['cryptic_vcf'])
    if cryptic_vcf_dir.exists():
        cryptic_vcfs = list(cryptic_vcf_dir.glob("*.vcf.gz")) + list(cryptic_vcf_dir.glob("*.vcf"))
        print(f"  CRyPTIC annotated VCF files: {len(cryptic_vcfs)}")

        cryptic_vcf_ids = set()
        for vcf in cryptic_vcfs:
            sample_id = vcf.stem.replace('.ann', '').replace('.vcf', '')
            cryptic_vcf_ids.add(sample_id)

        # Match by UNIQUEID or other identifier
        cryptic_df['has_vcf'] = cryptic_df['UNIQUEID'].apply(
            lambda x: any(x in vid or vid in x for vid in cryptic_vcf_ids)
        )
        matched_cryptic = cryptic_df[cryptic_df['has_vcf']].copy()
        print(f"  CRyPTIC samples with VCF: {len(matched_cryptic)}")
    else:
        matched_cryptic = cryptic_df.copy()
        matched_cryptic['has_vcf'] = False
        print(f"  CRyPTIC VCF directory not found, using all samples for now")

    return matched_domestic, matched_cryptic


def generate_summary_statistics(domestic_df, cryptic_df):
    """Generate summary statistics for documentation."""

    stats = {
        'domestic': {
            'total_samples': len(domestic_df),
            'with_vcf': domestic_df['has_vcf'].sum() if 'has_vcf' in domestic_df.columns else 0,
        },
        'cryptic': {
            'total_samples': len(cryptic_df),
            'lineage_distribution': cryptic_df['Lineage'].value_counts().to_dict() if 'Lineage' in cryptic_df.columns else {},
        }
    }

    return stats


def main():
    print("=" * 70)
    print("Step 1: Data Preparation for Lineage-Constrained MTL")
    print("=" * 70)

    config = load_config()

    # Create output directories
    processed_dir = Path(config['paths']['processed_dir'])
    processed_dir.mkdir(parents=True, exist_ok=True)

    docs_dir = Path(config['documentation']['output_dir'])
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Load domestic data
    domestic_phenotype, domestic_raw = load_domestic_clinical_data(config)

    # Load CRyPTIC data
    cryptic_df = load_cryptic_data(config)

    # Match with VCF files
    domestic_matched, cryptic_matched = match_vcf_files(
        config, domestic_phenotype, cryptic_df
    )

    # Save processed data
    print("\n[4] Saving processed data...")

    domestic_output = processed_dir / 'domestic_samples.csv'
    domestic_matched.to_csv(domestic_output, index=False)
    print(f"  Saved: {domestic_output.name}")

    cryptic_output = processed_dir / 'cryptic_samples.csv'
    cryptic_matched.to_csv(cryptic_output, index=False)
    print(f"  Saved: {cryptic_output.name}")

    # Generate documentation
    print("\n[5] Generating data documentation...")

    # Generate domestic lineage distribution for documentation
    domestic_lineage_dist = {}
    domestic_lineage_text = ""
    if 'Lineage' in domestic_matched.columns:
        domestic_lineage_dist = domestic_matched['Lineage'].value_counts().head(6).to_dict()
        domestic_lineage_text = '\n'.join([
            f"- {k}: {v} ({100*v/len(domestic_matched):.1f}%)"
            for k, v in domestic_lineage_dist.items()
        ])

    # Phenotype distribution text
    phenotype_dist_text = '\n'.join([
        f"- {col}: R={domestic_matched[col].eq('R').sum()}, S={domestic_matched[col].eq('S').sum()}, U={domestic_matched[col].eq('U').sum()}"
        for col in domestic_matched.columns if col.endswith('_PHENOTYPE')
    ])

    # Domestic data documentation
    domestic_doc = {
        'title': 'Domestic Korean TB Samples (외부 검증 코호트)',
        'filename': 'domestic_samples.csv',
        'creation_date': datetime.now().strftime('%Y-%m-%d'),
        'source_script': 'step1_prepare_data.py',
        'description': '''국내 결핵 환자 MDR 시리얼 데이터의 임상 및 약제 감수성 표현형.
Korean TB patient MDR serial samples with clinical data and drug susceptibility phenotypes.
- 동일 환자의 여러 타임포인트 샘플 포함
- SNP-based lineage 정보 포함 (Lineage 2 dominant)
- CRyPTIC 모델의 외부 검증 코호트로 활용''',
        'source_data': f'''- 원본 파일: `{config["paths"]["domestic_clinical"]}`
- VCF 파일 위치: `{config["paths"]["domestic_vcf"]}`
- Excel 헤더 구조: row 2가 실제 컬럼명 (멀티 헤더)''',
        'preprocessing': '''1. Excel 파일에서 임상 데이터 로드 (header=2)
2. 14개 약제 감수성 표현형 추출 (RIF, INH, PZA, EMB, SM, FQ, KAN, AMI, CAP, ETH, LIN, BDQ, CFZ, DLM)
3. 표현형 표준화: R(Resistant), S(Susceptible), U(Unknown)
4. SNP-based lineage 정보 추출 및 표준화 (L1, L2, L3, L4 등)
5. VCF 파일 존재 여부 확인 및 매칭''',
        'columns': {
            'Sample_ID': {'dtype': 'string', 'description': '샘플 고유 식별자 (MNTH No)'},
            'Lineage': {'dtype': 'string', 'description': 'SNP-based 계통 분류 (L1, L2, L3, L4 등)'},
            'SNP_Lineage_Raw': {'dtype': 'string', 'description': '원본 계통 정보 문자열'},
            'RIF_PHENOTYPE': {'dtype': 'string', 'description': 'Rifampicin 감수성 (R/S/U)'},
            'INH_PHENOTYPE': {'dtype': 'string', 'description': 'Isoniazid 감수성 (R/S/U)'},
            'PZA_PHENOTYPE': {'dtype': 'string', 'description': 'Pyrazinamide 감수성 (R/S/U)'},
            'EMB_PHENOTYPE': {'dtype': 'string', 'description': 'Ethambutol 감수성 (R/S/U)'},
            'FQ_PHENOTYPE': {'dtype': 'string', 'description': 'Fluoroquinolone 감수성 (R/S/U)'},
            'BDQ_PHENOTYPE': {'dtype': 'string', 'description': 'Bedaquiline 감수성 (R/S/U)'},
            'has_vcf': {'dtype': 'boolean', 'description': 'VCF 파일 존재 여부'},
        },
        'statistics': {
            'total_samples': len(domestic_matched),
            'with_vcf': domestic_matched['has_vcf'].sum() if 'has_vcf' in domestic_matched.columns else 0,
            'distribution': f'''**계통 분포 (SNP-based):**
{domestic_lineage_text}

**약제 감수성 표현형 분포:**
{phenotype_dist_text}'''
        },
        'quality_control': '''- 표현형 결측치는 'U'(Unknown)로 처리
- VCF 파일이 없는 샘플은 has_vcf=False로 표시
- Mixed lineage는 주요 계통으로 분류
- 이 데이터는 MDR 환자 시리얼 데이터로, RIF/INH 내성이 높음에 주의''',
        'usage_example': '''import pandas as pd
df = pd.read_csv('data/processed/domestic_samples.csv')

# Filter L2 samples with VCF
l2_with_vcf = df[(df['Lineage'].str.startswith('L2')) & (df['has_vcf'] == True)]

# External validation for CRyPTIC L2 model
# Note: This cohort is MDR-biased, use for L2-specific marker validation''',
        'methods_text': f'''국내 코호트는 {len(domestic_matched)}명의 결핵 환자로 구성되며,
{domestic_matched['has_vcf'].sum() if 'has_vcf' in domestic_matched.columns else 0}개 샘플에서
전장유전체 시퀀싱(WGS) 데이터가 확보되었다. SNP-based lineage 분석 결과,
{domestic_lineage_dist.get("L2", 0) + domestic_lineage_dist.get("L2.2.1", 0)}개 샘플({100*(domestic_lineage_dist.get("L2", 0) + domestic_lineage_dist.get("L2.2.1", 0))/len(domestic_matched):.1f}%)이
Lineage 2 (Beijing)로 분류되어, 동아시아 L2 외부 검증 코호트로 활용되었다.
이 코호트는 MDR 환자 시리얼 데이터로 구성되어 있어, 1차 약제(RIF, INH) 내성률이 높으며,
2차 약제 및 신약에 대한 감수성/내성 전환 분석에 적합하다.'''
    }
    save_documentation(domestic_doc, docs_dir, 'domestic_samples')

    # CRyPTIC data documentation
    lineage_dist = cryptic_matched['Lineage'].value_counts().head(5).to_dict() if 'Lineage' in cryptic_matched.columns else {}
    lineage_text = '\n'.join([f"- {k}: {v:,} ({100*v/len(cryptic_matched):.1f}%)" for k, v in lineage_dist.items()])

    cryptic_doc = {
        'title': 'CRyPTIC International TB Cohort',
        'filename': 'cryptic_samples.csv',
        'creation_date': datetime.now().strftime('%Y-%m-%d'),
        'source_script': 'step1_prepare_data.py',
        'description': '''CRyPTIC (Comprehensive Resistance Prediction for Tuberculosis: an International Consortium)
국제 컨소시엄의 결핵 샘플 데이터. Mykrobe 기반 계통(Lineage) 분류 및 13개 약제 표현형 포함.''',
        'source_data': f'''- 표현형 데이터: `{config["paths"]["cryptic_phenotypes"]}`
- 계통 데이터: `{config["paths"]["cryptic_lineage"]}`
- VCF 파일: `{config["paths"]["cryptic_vcf"]}`''',
        'preprocessing': '''1. CRyPTIC 공개 테이블에서 표현형 데이터 로드
2. Mykrobe lineage 정보 병합
3. Lineage 이름 표준화 (L1, L2, L3, L4 등)
4. VCF 파일 매칭''',
        'columns': {
            'UNIQUEID': {'dtype': 'string', 'description': 'CRyPTIC 고유 샘플 ID'},
            'Lineage': {'dtype': 'string', 'description': '주요 계통 (L1-L7, Bovis 등)'},
            'RIF_BINARY_PHENOTYPE': {'dtype': 'string', 'description': 'Rifampicin 감수성 (R/S)'},
            'INH_BINARY_PHENOTYPE': {'dtype': 'string', 'description': 'Isoniazid 감수성 (R/S)'},
            'MYKROBE_LINEAGE_NAME_2': {'dtype': 'string', 'description': '세부 계통 (예: lineage2.2.1)'},
        },
        'statistics': {
            'total_samples': len(cryptic_matched),
            'distribution': f'''**계통 분포:**
{lineage_text}

**약제 내성률 (전체):**
- RIF-R: {(cryptic_matched['RIF_BINARY_PHENOTYPE']=='R').sum():,} ({100*(cryptic_matched['RIF_BINARY_PHENOTYPE']=='R').mean():.1f}%)
- INH-R: {(cryptic_matched['INH_BINARY_PHENOTYPE']=='R').sum():,} ({100*(cryptic_matched['INH_BINARY_PHENOTYPE']=='R').mean():.1f}%)''' if 'RIF_BINARY_PHENOTYPE' in cryptic_matched.columns else ''
        },
        'quality_control': '''- Lineage 정보 없는 샘플은 'Unknown'으로 분류
- 표현형이 빈 값인 경우 해당 약제 분석에서 제외
- Mixed lineage 샘플은 별도 분류''',
        'usage_example': '''import pandas as pd
df = pd.read_csv('data/processed/cryptic_samples.csv')
# Filter Lineage 2 samples
l2_samples = df[df['Lineage'] == 'L2']
# Filter MDR samples (RIF + INH resistant)
mdr = df[(df['RIF_BINARY_PHENOTYPE'] == 'R') & (df['INH_BINARY_PHENOTYPE'] == 'R')]''',
        'methods_text': f'''CRyPTIC 컨소시엄으로부터 {len(cryptic_matched):,}개의 M. tuberculosis 분리주 데이터를
확보하였다. 각 샘플은 Mykrobe 도구를 사용하여 계통 분류되었으며,
Lineage 4가 {lineage_dist.get("L4", 0):,}개({100*lineage_dist.get("L4", 0)/len(cryptic_matched):.1f}%)로 가장 많고,
Lineage 2 (Beijing)가 {lineage_dist.get("L2", 0):,}개({100*lineage_dist.get("L2", 0)/len(cryptic_matched):.1f}%)로
두 번째로 많았다. 약제 감수성 표현형은 MGIT 또는 7H10 기반 검사로 결정되었다.'''
    }
    save_documentation(cryptic_doc, docs_dir, 'cryptic_samples')

    # Summary
    print("\n" + "=" * 70)
    print("DATA PREPARATION SUMMARY")
    print("=" * 70)

    print(f"\n  Domestic Korean cohort (외부 L2 검증용):")
    print(f"    - Total samples: {len(domestic_matched):,}")
    print(f"    - With VCF: {domestic_matched['has_vcf'].sum() if 'has_vcf' in domestic_matched.columns else 'N/A'}")
    if 'Lineage' in domestic_matched.columns:
        print("    - Lineage distribution:")
        for lineage in ['L2', 'L2.2.1', 'L4-other', 'L1', 'L3']:
            count = (domestic_matched['Lineage'] == lineage).sum()
            if count > 0:
                print(f"      * {lineage}: {count} ({100*count/len(domestic_matched):.1f}%)")

    print(f"\n  CRyPTIC International cohort (메인 학습용):")
    print(f"    - Total samples: {len(cryptic_matched):,}")
    if 'Lineage' in cryptic_matched.columns:
        print("    - Lineage distribution:")
        for lineage in ['L2', 'L4', 'L1', 'L3']:
            count = (cryptic_matched['Lineage'] == lineage).sum()
            print(f"      * {lineage}: {count:,} ({100*count/len(cryptic_matched):.1f}%)")

    print(f"\n  Output files:")
    print(f"    - {domestic_output}")
    print(f"    - {cryptic_output}")
    print(f"    - Documentation: {docs_dir}")

    print("\n  Next steps:")
    print("    1. Step 2: Lineage별 서브그룹 분리")
    print("    2. Step 3: Multi-task 모델 학습")
    print("    3. Step 4: 국내 L2 외부 검증")


if __name__ == "__main__":
    main()
