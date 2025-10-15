import os
import math
import json
import random
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import pandas as pd


RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)
random.seed(RNG_SEED)

# Project-wide constants from the paper
N_TOTAL = 701
N_WITH_LESIONS = 276  # 39.37%
N_WITHOUT_LESIONS = N_TOTAL - N_WITH_LESIONS

# Protective measures
N_PROTECTIVE = 287  # 40.94%
N_NO_PROTECTIVE = N_TOTAL - N_PROTECTIVE
N_LESIONS_PROTECTIVE = 82   # 28.6% of 287
N_LESIONS_NO_PROTECTIVE = 194  # 46.9% of 414

# Irritant exposure
N_EXPOSED = 526  # 75%
N_NOT_EXPOSED = N_TOTAL - N_EXPOSED
# Target exposed prevalence = 48.5% among exposed -> ~255 lesions in exposed
TARGET_LESIONS_EXPOSED = 255  # we will achieve this exactly; non-exposed lesions become 21

# Occupational vs non-occupational lesions
N_OCCUPATIONAL = 94  # 34.05% of lesions
N_NON_OCCUPATIONAL = N_WITH_LESIONS - N_OCCUPATIONAL  # 182

# Occupational categories (as percent of ALL lesions, summing to ~34.1%)
N_FRICTION = 44   # 15.9% of 276 -> 43.9 ≈ 44
N_ACD = 33        # 12% of 276 -> 33.1 ≈ 33
N_ICD = 17        # 6.2% of 276 -> 17.1 ≈ 17

# ACD distribution (counts) among the 33 ACD cases
ACD_SITE_COUNTS = {
    'hand': 20,         # 60.6%
    'hand_foot': 8,     # 24.25%
    'leg': 4,           # 12.12%
    'eyelid': 1,        # 3.03%
}

# Patch testing: 20 tested (subset of ACD with hand or hand_foot), 7 positive across 8 total reactions
PATCH_TESTED_N = 20
PATCH_POSITIVE_SUBJECTS = 7
PATCH_POSITIVE_REACTIONS = {
    'thiuram mix': 3,
    'nickel sulphate': 2,
    'paraphenylenediamine': 1,
    'fragrance mix': 1,
    'nitrofurazone': 1,
}

# Non-occupational categories (counts) — includes both infectious and non-infectious
N_PLE = 17               # polymorphic light eruption (6.2% of all lesions)
N_ONYCHOMYCOSIS = 9      # (3.3% of all lesions)
# Remaining non-occupational lesions distributed across buckets below to sum 182 total
NON_OCCUPATIONAL_EXTRA = {
    'other_fungal_infection': 40,
    'bacterial_infection': 25,
    'parasitic_infection': 8,
    'viral_infection': 12,
    'arthropod_bite': 25,
    'melasma': 20,
    'other_noninfectious': 26,
}

FRUIT_TYPES = [
    ('apple', 0.60),
    ('pear', 0.10),
    ('walnut', 0.10),
    ('almond', 0.06),
    ('cherry', 0.06),
    ('strawberry', 0.04),
    ('grapes', 0.04),
]


def weighted_choice(labels_weights: List[tuple], size: int) -> List[str]:
    labels = [lw[0] for lw in labels_weights]
    weights = np.array([lw[1] for lw in labels_weights], dtype=float)
    weights = weights / weights.sum()
    return rng.choice(labels, size=size, replace=True, p=weights).tolist()


def assign_indices(total_n: int, count: int, exclude: set | None = None) -> List[int]:
    exclude = exclude or set()
    available = list(sorted(set(range(total_n)) - exclude))
    chosen = rng.choice(available, size=count, replace=False).tolist()
    return chosen


def build_dataset() -> pd.DataFrame:
    df = pd.DataFrame({'worker_id': np.arange(1, N_TOTAL + 1)})

    # Protective usage assignment
    protective_idx = set(assign_indices(N_TOTAL, N_PROTECTIVE))
    df['uses_protective'] = df['worker_id'].apply(lambda wid: wid - 1 in protective_idx)

    # Lesion assignment by protective usage to hit exact marginals
    lesion_idx = set()
    protective_ids = df[df['uses_protective']].index.to_list()
    non_protective_ids = df[~df['uses_protective']].index.to_list()

    lesion_protective = rng.choice(protective_ids, size=N_LESIONS_PROTECTIVE, replace=False).tolist()
    lesion_idx.update(lesion_protective)

    lesion_non_protective = rng.choice(non_protective_ids, size=N_LESIONS_NO_PROTECTIVE, replace=False).tolist()
    lesion_idx.update(lesion_non_protective)

    assert len(lesion_idx) == N_WITH_LESIONS
    df['has_lesion'] = df.index.isin(lesion_idx)

    # Irritant exposure assignment to hit total exposed and targeted lesion count among exposed
    exposed_idx = set()

    # First, choose TARGET_LESIONS_EXPOSED among lesion cases to be exposed
    lesion_indices = [i for i in df.index if df.at[i, 'has_lesion']]
    exposed_lesion_indices = rng.choice(lesion_indices, size=TARGET_LESIONS_EXPOSED, replace=False).tolist()
    exposed_idx.update(exposed_lesion_indices)

    # Fill remaining exposure slots with non-lesion individuals
    remaining_exposed_slots = N_EXPOSED - len(exposed_idx)
    non_lesion_indices = [i for i in df.index if not df.at[i, 'has_lesion']]
    extra_exposed = rng.choice(non_lesion_indices, size=remaining_exposed_slots, replace=False).tolist()
    exposed_idx.update(extra_exposed)

    assert len(exposed_idx) == N_EXPOSED
    df['exposed_irritants'] = df.index.isin(exposed_idx)

    # Demographics
    # Sex: approximate skew towards male workforce
    df['sex'] = rng.choice(['male', 'female'], size=N_TOTAL, p=[0.7, 0.3])

    # Age: 18-70, centered ~38, with reasonable spread
    ages = np.clip(rng.normal(loc=38, scale=11, size=N_TOTAL).round().astype(int), 18, 70)
    df['age'] = ages

    # Years in field: lesions have higher mean to induce positive correlation
    years = np.zeros(N_TOTAL, dtype=int)
    lesion_mask = df['has_lesion'].values
    n_les = lesion_mask.sum()
    years_les = np.clip(rng.normal(loc=12, scale=6, size=n_les), 0, 45)
    years_no = np.clip(rng.normal(loc=8, scale=6, size=N_TOTAL - n_les), 0, 45)
    years[lesion_mask] = years_les.round().astype(int)
    years[~lesion_mask] = years_no.round().astype(int)
    df['years_in_field'] = years

    # Hours per day in field
    hours = np.clip(rng.normal(loc=8.5, scale=1.5, size=N_TOTAL), 4.0, 12.0)
    df['hours_per_day'] = hours.round(1)

    # Fruit type assignment
    df['fruit_type'] = weighted_choice(FRUIT_TYPES, size=N_TOTAL)

    # Walnut staining (juglone-related hyperpigmentation) indicator — not counted as lesion type
    df['walnut_staining'] = (df['fruit_type'] == 'walnut')

    # Lesion categories
    df['lesion_category'] = None
    df.loc[~df['has_lesion'], 'lesion_category'] = 'none'

    # Assign occupational categories
    lesion_indices_shuffled = rng.permutation(lesion_indices).tolist()
    cursor = 0

    # Friction-related
    friction_ids = lesion_indices_shuffled[cursor:cursor + N_FRICTION]
    cursor += N_FRICTION
    df.loc[friction_ids, 'lesion_category'] = 'friction_related'

    # Allergic contact dermatitis
    acd_ids = lesion_indices_shuffled[cursor:cursor + N_ACD]
    cursor += N_ACD
    df.loc[acd_ids, 'lesion_category'] = 'allergic_contact_dermatitis'

    # Irritant contact dermatitis
    icd_ids = lesion_indices_shuffled[cursor:cursor + N_ICD]
    cursor += N_ICD
    df.loc[icd_ids, 'lesion_category'] = 'irritant_contact_dermatitis'

    # Non-occupational categories (remaining lesion cases)
    remaining_ids = lesion_indices_shuffled[cursor:]

    # Fixed-count assignments for PLE and onychomycosis
    ple_ids = remaining_ids[:N_PLE]
    start = N_PLE
    ony_ids = remaining_ids[start:start + N_ONYCHOMYCOSIS]
    start += N_ONYCHOMYCOSIS

    df.loc[ple_ids, 'lesion_category'] = 'polymorphic_light_eruption'
    df.loc[ony_ids, 'lesion_category'] = 'onychomycosis'

    # Distribute the rest per NON_OCCUPATIONAL_EXTRA
    start_idx = start
    for cat, count in NON_OCCUPATIONAL_EXTRA.items():
        end_idx = start_idx + count
        ids = remaining_ids[start_idx:end_idx]
        df.loc[ids, 'lesion_category'] = cat
        start_idx = end_idx

    # Sanity checks
    assert (df['lesion_category'] != 'none').sum() == N_WITH_LESIONS
    assert (df['lesion_category'] == 'friction_related').sum() == N_FRICTION
    assert (df['lesion_category'] == 'allergic_contact_dermatitis').sum() == N_ACD
    assert (df['lesion_category'] == 'irritant_contact_dermatitis').sum() == N_ICD

    # ACD site distribution
    df['acd_site'] = None
    if N_ACD > 0:
        acd_ids_list = df.index[df['lesion_category'] == 'allergic_contact_dermatitis'].tolist()
        rng.shuffle(acd_ids_list)
        s = 0
        for site, count in ACD_SITE_COUNTS.items():
            e = s + count
            site_ids = acd_ids_list[s:e]
            df.loc[site_ids, 'acd_site'] = site
            s = e

    # Patch testing (subset of ACD with hand/hand_foot)
    df['patch_tested'] = False
    df['patch_positive'] = False
    df['patch_allergens'] = ''

    acd_hand_like = df.index[(df['lesion_category'] == 'allergic_contact_dermatitis') & (df['acd_site'].isin(['hand', 'hand_foot']))].tolist()
    tested_ids = rng.choice(acd_hand_like, size=min(PATCH_TESTED_N, len(acd_hand_like)), replace=False).tolist() if acd_hand_like else []
    df.loc[tested_ids, 'patch_tested'] = True

    # Assign positives across allergens
    if tested_ids:
        positive_subject_ids = rng.choice(tested_ids, size=min(PATCH_POSITIVE_SUBJECTS, len(tested_ids)), replace=False).tolist()
        # Choose one subject to have two reactions if possible
        multi_id = positive_subject_ids[0] if positive_subject_ids else None
        # Build a list of allergen assignments (8 reactions total)
        allergen_reactions = []
        for allergen, count in PATCH_POSITIVE_REACTIONS.items():
            allergen_reactions.extend([allergen] * count)
        rng.shuffle(allergen_reactions)

        # Distribute one reaction to each positive subject first
        subj_iter = iter(positive_subject_ids)
        leftovers: List[str] = []
        for allergen in allergen_reactions:
            try:
                sid = next(subj_iter)
                df.at[sid, 'patch_positive'] = True
                if df.at[sid, 'patch_allergens']:
                    df.at[sid, 'patch_allergens'] += f"|{allergen}"
                else:
                    df.at[sid, 'patch_allergens'] = allergen
            except StopIteration:
                leftovers.append(allergen)
        # Assign leftover reactions to the first subject (multi)
        if leftovers and multi_id is not None:
            for allergen in leftovers:
                df.at[multi_id, 'patch_positive'] = True
                if df.at[multi_id, 'patch_allergens']:
                    df.at[multi_id, 'patch_allergens'] += f"|{allergen}"
                else:
                    df.at[multi_id, 'patch_allergens'] = allergen

    # Mark occupational flag
    df['is_occupational_lesion'] = df['lesion_category'].isin([
        'friction_related', 'allergic_contact_dermatitis', 'irritant_contact_dermatitis'
    ])

    return df


def main() -> None:
    os.makedirs('data', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    df = build_dataset()
    out_csv = os.path.join('data', 'workers.csv')
    df.to_csv(out_csv, index=False)

    # Log summary to console for quick verification
    n = len(df)
    n_les = int(df['has_lesion'].sum())
    n_occ = int(df['is_occupational_lesion'].sum())
    n_non = n_les - n_occ

    print(f"Saved {out_csv}")
    print(f"Total workers: {n}")
    print(f"With lesions: {n_les} ({n_les/n:.1%})")
    print(f"Occupational lesions: {n_occ}")
    print(f"Non-occupational lesions: {n_non}")


if __name__ == '__main__':
    main()
