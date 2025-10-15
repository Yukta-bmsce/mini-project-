## Dermatological Disorders in Fruit Growers — Reproducible Analysis Project

This project reconstructs, with a synthetic dataset, the key findings from:

- Bashir Y, Hassan I, Zeerak S, et al. Profile of Dermatological Disorders Among Workers Involved in Fruit Growing Industry of Kashmir Valley in North India. Indian Dermatology Online Journal. 2022;13(3):334–339. DOI: 10.4103/idoj.idoj_597_21.

### What this project provides
- Synthetic dataset (`data/workers.csv`) reflecting the paper's reported totals and proportions (701 workers, lesion prevalence, occupational vs non-occupational breakdown, key categories like friction-related injuries, allergic/irritant contact dermatitis, PL E, onychomycosis, etc.).
- Analysis script that reproduces headline statistics, runs association tests (protective measures, irritant exposure), and evaluates correlation between years in field and skin lesions.
- Publication-quality figures and an auto-generated Markdown report in `reports/`.

### Install and run
```bash
make all
```
This will install Python dependencies, generate the synthetic dataset, run the analysis, and produce outputs under `figures/` and `reports/`.

If you want to run steps individually:
```bash
make install
make data
make analysis
```

### Notes on fidelity to the paper
- The synthetic data exactly matches: total workers (701), total with lesions (276), occupational (94) vs non-occupational (182), and the occupational category split (friction ≈44, ACD ≈33, ICD ≈17). ACD subsite distribution (hand, hand–foot, leg, eyelid) is matched, and patch testing (20 tested, 7 positive, 8 total positive reactions across specified allergens) is mirrored.
- Protective equipment usage and its association with disease is matched at the margin (287 users; 28.6% prevalence among users vs 46.9% among non-users).
- Irritant exposure share (526 exposed) and exposed prevalence is set to 48.5% among the exposed. Because the paper's marginals are mutually inconsistent when combined with other exact totals, the remaining non-exposed prevalence necessarily deviates; this is documented in the report.

### Outputs
- `data/workers.csv`: Synthetic row-level dataset.
- `figures/`: Charts (lesion categories, protective vs lesions, exposure vs lesions, years vs lesion status, patch allergens).
- `reports/report.md`: Summary of methods, key statistics, and test results with figure references.

### Reproducibility
- All scripts are deterministic via fixed RNG seeds.
- Python versions pinned in `requirements.txt`.

### License
- Code in this repo is MIT-licensed. The original article is © Indian Dermatology Online Journal / Wolters Kluwer – Medknow.
