import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_dirs():
    os.makedirs('figures', exist_ok=True)
    os.makedirs('reports', exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv('data/workers.csv')
    # Cast booleans robustly
    for col in ['uses_protective', 'has_lesion', 'exposed_irritants', 'walnut_staining', 'patch_tested', 'patch_positive', 'is_occupational_lesion']:
        if col in df.columns:
            df[col] = df[col].astype(bool)
    return df


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    n_les = int(df['has_lesion'].sum())
    n_no = n - n_les

    # Occupational breakdown
    occ_counts = df.loc[df['has_lesion'], 'is_occupational_lesion'].value_counts()
    n_occ = int(occ_counts.get(True, 0))
    n_non = n_les - n_occ

    # Category counts (lesion cases only)
    cat_counts = df.loc[df['has_lesion'], 'lesion_category'].value_counts().sort_values(ascending=False)

    # ACD site distribution
    acd_site_counts = df.loc[df['lesion_category'] == 'allergic_contact_dermatitis', 'acd_site'].value_counts()

    # Patch testing summary
    tested = df[df['patch_tested']]
    patch_summary = {
        'n_tested': len(tested),
        'n_positive': int(tested['patch_positive'].sum()),
        'allergen_counts': Counter(a for s in tested.loc[tested['patch_positive'], 'patch_allergens'] for a in (s.split('|') if isinstance(s, str) and s else []))
    }

    # Protective association
    ct_prot = pd.crosstab(df['uses_protective'], df['has_lesion'])
    chi2_p_prot = chi2_contingency(ct_prot)[1]

    # Exposure association
    ct_expo = pd.crosstab(df['exposed_irritants'], df['has_lesion'])
    chi2_p_expo = chi2_contingency(ct_expo)[1]

    # Years in field correlation (Spearman)
    rho, p_spear = spearmanr(df['years_in_field'], df['has_lesion'].astype(int))

    return {
        'n': n,
        'n_les': n_les,
        'n_no': n_no,
        'n_occ': n_occ,
        'n_non': n_non,
        'cat_counts': cat_counts,
        'acd_site_counts': acd_site_counts,
        'patch_summary': patch_summary,
        'ct_prot': ct_prot,
        'ct_expo': ct_expo,
        'chi2_p_prot': chi2_p_prot,
        'chi2_p_expo': chi2_p_expo,
        'spearman_rho': rho,
        'spearman_p': p_spear,
    }


def plot_figures(df: pd.DataFrame):
    sns.set_context('talk')
    sns.set_style('whitegrid')

    # Figure 1: Lesion categories bar chart
    plt.figure(figsize=(12, 6))
    cat_counts = df.loc[df['has_lesion'], 'lesion_category'].value_counts()
    order = cat_counts.index
    sns.barplot(x=cat_counts.index, y=cat_counts.values, order=order, color='#4C78A8')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Count')
    plt.title('Lesion categories among affected workers (n=276)')
    plt.tight_layout()
    plt.savefig('figures/lesion_categories.png', dpi=150)
    plt.close()

    # Figure 2: Protective measures vs lesion prevalence
    plt.figure(figsize=(6, 5))
    ct = pd.crosstab(df['uses_protective'], df['has_lesion'])
    prev = (ct[True] / ct.sum(axis=1)).rename({False: 'no', True: 'yes'})
    prev.plot(kind='bar', color=['#72B7B2', '#E45756'])
    plt.ylabel('Prevalence')
    plt.ylim(0, 0.6)
    plt.title('Lesion prevalence by protective equipment use')
    plt.tight_layout()
    plt.savefig('figures/protective_prevalence.png', dpi=150)
    plt.close()

    # Figure 3: Exposure vs lesion prevalence
    plt.figure(figsize=(6, 5))
    ct = pd.crosstab(df['exposed_irritants'], df['has_lesion'])
    prev = (ct[True] / ct.sum(axis=1)).rename({False: 'not exposed', True: 'exposed'})
    prev.plot(kind='bar', color=['#59A14F', '#E15759'])
    plt.ylabel('Prevalence')
    plt.ylim(0, 0.6)
    plt.title('Lesion prevalence by irritant exposure')
    plt.tight_layout()
    plt.savefig('figures/exposure_prevalence.png', dpi=150)
    plt.close()

    # Figure 4: Years in field vs lesion status (boxplot)
    plt.figure(figsize=(6, 5))
    sns.boxplot(x=df['has_lesion'].map({False: 'no lesion', True: 'lesion'}), y=df['years_in_field'], palette=['#4C78A8', '#F58518'])
    plt.xlabel('Status')
    plt.ylabel('Years in field')
    plt.title('Years in field by lesion status')
    plt.tight_layout()
    plt.savefig('figures/years_vs_lesion.png', dpi=150)
    plt.close()

    # Figure 5: Patch test allergen counts
    tested_pos = df[df['patch_positive']]
    if not tested_pos.empty:
        allergens = []
        for s in tested_pos['patch_allergens']:
            if isinstance(s, str) and s:
                allergens.extend(s.split('|'))
        if allergens:
            counts = pd.Series(allergens).value_counts()
            plt.figure(figsize=(7, 5))
            sns.barplot(x=counts.index, y=counts.values, color='#B279A2')
            plt.xticks(rotation=45, ha='right')
            plt.ylabel('Reactions')
            plt.title('Patch test positive reactions by allergen')
            plt.tight_layout()
            plt.savefig('figures/patch_allergens.png', dpi=150)
            plt.close()


def write_report(summary: dict):
    lines = []
    lines.append('# Synthetic Reconstruction Report')
    lines.append('')
    lines.append('This report summarizes a synthetic reconstruction of key findings from the Kashmir fruit growers dermatology study.')
    lines.append('')

    lines.append('## Headline numbers')
    lines.append(f"- Total workers: {summary['n']}")
    lines.append(f"- With lesions: {summary['n_les']} ({summary['n_les']/summary['n']:.1%})")
    lines.append(f"- Occupational lesions: {summary['n_occ']}")
    lines.append(f"- Non-occupational lesions: {summary['n_non']}")
    lines.append('')

    lines.append('## Lesion categories (counts)')
    for cat, cnt in summary['cat_counts'].items():
        lines.append(f"- {cat}: {cnt}")
    lines.append('')

    if not summary['acd_site_counts'].empty:
        lines.append('## Allergic contact dermatitis (ACD) sites')
        for site, cnt in summary['acd_site_counts'].items():
            lines.append(f"- {site}: {cnt}")
        lines.append('')

    ps = summary['patch_summary']
    lines.append('## Patch testing')
    lines.append(f"- Tested: {ps['n_tested']}")
    lines.append(f"- Positive subjects: {ps['n_positive']}")
    if ps['allergen_counts']:
        lines.append('- Positive reactions by allergen:')
        for allergen, cnt in ps['allergen_counts'].items():
            lines.append(f"  - {allergen}: {cnt}")
    lines.append('')

    # Protective association
    ct_prot = summary['ct_prot']
    prev_users = ct_prot.loc[True, True] / ct_prot.loc[True].sum()
    prev_non = ct_prot.loc[False, True] / ct_prot.loc[False].sum()
    lines.append('## Associations')
    lines.append(f"- Lesion prevalence among protective users: {prev_users:.1%} (n={int(ct_prot.loc[True, True])}/{int(ct_prot.loc[True].sum())}), p={summary['chi2_p_prot']:.4g}")
    lines.append(f"- Lesion prevalence among non-users: {prev_non:.1%} (n={int(ct_prot.loc[False, True])}/{int(ct_prot.loc[False].sum())})")

    # Exposure association
    ct_expo = summary['ct_expo']
    prev_exposed = ct_expo.loc[True, True] / ct_expo.loc[True].sum()
    prev_not = ct_expo.loc[False, True] / ct_expo.loc[False].sum()
    lines.append(f"- Lesion prevalence among exposed: {prev_exposed:.1%} (n={int(ct_expo.loc[True, True])}/{int(ct_expo.loc[True].sum())}), p={summary['chi2_p_expo']:.4g}")
    lines.append(f"- Lesion prevalence among not exposed: {prev_not:.1%} (n={int(ct_expo.loc[False, True])}/{int(ct_expo.loc[False].sum())})")
    lines.append('')

    lines.append('## Years in field correlation')
    lines.append(f"- Spearman rho = {summary['spearman_rho']:.3f}, p = {summary['spearman_p']:.4g}")
    lines.append('')

    lines.append('## Figures')
    lines.append('![](../figures/lesion_categories.png)')
    lines.append('')
    lines.append('![](../figures/protective_prevalence.png)')
    lines.append('')
    lines.append('![](../figures/exposure_prevalence.png)')
    lines.append('')
    lines.append('![](../figures/years_vs_lesion.png)')
    lines.append('')
    if os.path.exists('figures/patch_allergens.png'):
        lines.append('![](../figures/patch_allergens.png)')
        lines.append('')

    with open('reports/report.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def main():
    ensure_dirs()
    df = load_data()
    summary = summarize(df)
    plot_figures(df)
    write_report(summary)
    print('Analysis complete. See figures/ and reports/report.md')


if __name__ == '__main__':
    main()
