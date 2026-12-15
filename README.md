# SciHelix

**Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents**

SciHelix starts from the evidence selected by a scientific agent. It estimates whether that evidence is sufficient, whether an additional resource is needed and which candidate can supply the missing input. The [preprint](paper/scihelix-paper.pdf) reports paired results on SciBench, DS-1000, MedCalc, GeoMMBench and SciAgentGym.

## Reproduce the results

Run the following from the repository root with Python 3.10 or later. The default check uses only the standard library and makes no model calls.

```sh
python reproduce.py check
```

This verifies the release hashes and recomputes the estimates in [expected-output.txt](evidence/expected-output.txt). The main 9B experiment has 728 tasks, ten initial selectors and three repeats. The 21,840 comparisons contain 511 repairs and 119 regressions. The [data dictionary](evidence/README.md) explains the distinct sample units for the main results, component tests and routing controls.

| Evidence | Paper | Input |
|---|---|---|
| Accuracy, repair rate, changes in tokens | Table 1 and Figures 3, 6 and 7 | `evidence/main.csv` |
| Heterogeneous additions | Table 2 and Figure 5 | `evidence/heterogeneous.csv` |
| First-repeat component tests | Figure 4 and Table 9 | `evidence/first_repeat.csv` |
| Solver size and family | Tables 3, 13 and 14 | `evidence/backbones.json` |
| Screening and observed candidate grades | Table 10 and Appendix B.2 | `evidence/screening.csv`, `evidence/partner_grades.csv` |
| Supervision of Compatibility | Table 16 | `evidence/supervision.csv` |

The table maps each analysis to its main inputs. The public files reproduce the paired estimates. They omit raw prompts, images outside the paper, private responses and unobserved candidate outcomes. The 728-item screening replay starts from a different set of initial answers than the first-repeat component tests. Compare policies within each experiment.

## Run the frozen models

```sh
python -m pip install -r reproduction/requirements-model.txt
python reproduce.py model
```

The [implementation](scihelix/__init__.py) includes the semantic and role encoder, the three decision outputs and the original selection rule. The encoder takes a 384-dimensional text vector plus input and output role indicators. The router takes an ordered matrix of 38 features per plan. Row zero is the initial plan. The remaining rows represent candidate plans. The model check uses synthetic features to validate the interfaces.

```python
from pathlib import Path
from scihelix import Router, route

router = Router(Path("scihelix/weights/append.json"))

def choose_plan(plan_features):
    decision = route(router, plan_features, observed="unknown")
    return decision.index, decision.reason
```

The three JSON files contain the trained heads and normalization statistics. The first two checkpoints cover augmentation and standalone selection on SciBench and DS-1000. The joint checkpoint covers MedCalc, GeoMMBench and SciAgentGym. The [model index](reproduction/models.json) records the original hashes. New end-to-end inference requires the benchmark inputs, initial selector, host model and evaluator.

## Build the paper

```sh
python -m pip install PyMuPDF
python reproduce.py paper
```

The build uses pdfLaTeX and BibTeX from TeX Live 2026. It reads the [main source](paper/scihelix-paper.tex) and its dependencies, then checks each page at 144 dpi, link destinations and embedded Type 1 fonts against the archived PDF. The rebuilt file goes to `.build/scihelix-paper.pdf`. Rendering comparisons are sensitive to TeX and PyMuPDF versions.

## Research workspace

In an author checkout, `python reproduce.py native` verifies the full private archive and replays the recorded outcomes offline. It also compares the released model outputs against the original implementation. The optional `figures` command rebuilds the final vector artwork from the retained design inputs. The `restore` command materializes the full private tree for protocol inspection and training work. These commands require the private `local/` directory and its separate environment. See its local guide for details.

To create a fresh distribution, run `python reproduce.py export`. The file list is fixed in [SHA256SUMS](reproduction/SHA256SUMS). The exported ZIP omits Git history, machine settings, raw benchmark material and service credentials. Check publication and redistribution permissions before uploading.
