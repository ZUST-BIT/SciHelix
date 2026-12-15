# SciHelix

SciHelix helps scientific agents decide when to add evidence to an existing plan. If the plan needs an input that the selected resources cannot provide, SciHelix looks for a complementary resource that supplies it.

[Preprint](paper/scihelix-paper.pdf) | [Routing code](scihelix/__init__.py) | [Model weights](scihelix/weights) | [Data guide](evidence/README.md)

[![SciHelix framework showing offline training, online evidence routing and a worked example with lab data](paper/scihelix-method.png)](paper/scihelix-method.pdf)

## Results

SciHelix improved accuracy on **all five benchmarks** with Qwen3.5-4B, 9B and 27B. MedCalc showed the largest gain at every size. Each bar compares the same agent with and without SciHelix across ten selectors and three repeats per task.

[![Accuracy gains in percentage points for Qwen3.5-4B, 9B and 27B across five benchmarks. Gains range from 0.23 to 4.19 points.](paper/accuracy-gains.png)](evidence/backbones.json)

### What changed for Qwen3.5-9B?

Accuracy improved in **43 of 50** selector and benchmark combinations. Across 21,840 paired runs, SciHelix corrected 511 errors and changed 119 correct answers to incorrect ones, yielding **392 more correct answers** overall.

| Benchmark | Before | With SciHelix | Repairs | Heterogeneous Repairs | Regressions | More Correct |
|:---|---:|---:|---:|---:|---:|---:|
| SciBench | 55.16% | 56.08% | 31 | 23 | 3 | +28 |
| DS-1000 | 33.19% | 34.81% | 123 | 25 | 53 | +70 |
| MedCalc | 37.15% | 40.79% | 194 | 189 | 0 | +194 |
| GeoMMBench | 57.12% | 58.00% | 132 | 123 | 63 | +69 |
| SciAgentGym | 65.15% | 67.50% | 31 | 31 | 0 | +31 |
| **Overall** | **47.72%** | **49.51%** | **511** | **391** | **119** | **+392** |

Of the 511 repairs, **391 involved heterogeneous evidence** across 67 distinct tasks. These runs combined resources from different sources, domains or knowledge types.

Token use stayed the same in **59.3%** of paired runs. Total token use across all runs rose by **46.4%**.

## Quick start

Clone the repository and run the offline check with Python 3.10 or later.

```sh
git clone https://github.com/ZUST-BIT/SciHelix.git
cd SciHelix
python reproduce.py check
```

The check verifies file hashes and recomputes the results from the included records. It uses only the Python standard library and requires no API keys.

## Run the models

```sh
python -m pip install -r reproduction/requirements-model.txt
python reproduce.py model
```

This loads the encoder and routing checkpoints on CPU and tests them with synthetic inputs. To use the router in an agent, pass one row of 38 features per plan. Put the current plan first, followed by the alternatives.

```python
from scihelix import Router, route

router = Router("scihelix/weights/append.json")

def choose_plan(plan_features):
    choice = route(router, plan_features, observed="unknown")
    return choice.index, choice.reason
```

An index of zero keeps the current plan. Any other index selects the corresponding alternative. The host agent supplies the plan features and executes the selected plan.
