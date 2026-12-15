# SciHelix

SciHelix helps scientific agents decide when to add evidence to an existing plan. If the plan needs an input that the selected resources cannot provide, SciHelix looks for a complementary resource that supplies it.

[Preprint](paper/scihelix-paper.pdf) | [Routing code](scihelix/__init__.py) | [Model weights](scihelix/weights) | [Data guide](evidence/README.md)

[![SciHelix framework showing offline training, online evidence routing and a worked example with lab data](paper/scihelix-method.png)](paper/scihelix-method.pdf)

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
