<div align="center">

# DREAM-POI

**Are Complex Models Really Learning to Explore?**  
**Revisiting Modeling and Evaluation in Next-POI Recommendation**

[Try NBDIG](#try-nbdig) · [Prepare data](#prepare-data) · [Train and evaluate](#train-and-evaluate) · [Compare rankings](#compare-rankings) · [Code map](#code-map)

</div>

**How often does a next-POI model predict a place the user has never visited?** Overall accuracy can hide this distinction. The MLP Probe measures how far personal history alone can take a model. NBDIG measures how much it learns about revisits and first visits, accounting for the size of each candidate pool.

DREAM-POI splits the city catalog into visited and unvisited places for each query. Two experts score the pools independently. A behavior gate estimates the probability of a first visit, and the model combines both pools into one ranking.

[![DREAM-POI splits the catalog, scores visited and unvisited places, then calibrates and combines the scores for top-K ranking.](assets/architecture.png)](assets/architecture.png)

<p align="center"><em>Figure 3 from the paper. Blue denotes revisits, orange denotes first visits, and purple denotes the behavior gate.</em></p>

## Try NBDIG

Run the [six-query example](examples/ranks.csv) from the repository root. The standalone evaluator only needs NumPy.

```bash
python -m pip install numpy
python nbdig.py examples/ranks.csv --catalog-size 100 --k 1 10
```

| Example | Acc@K | Revisit Acc@K | First-visit Acc@K | NBDIG@K |
| :--- | ---: | ---: | ---: | ---: |
| K = 1 | 33.33% | 33.33% | 33.33% | **18.87%** |
| K = 10 | 66.67% | 66.67% | 66.67% | **38.50%** |

**Normalized Behavior-Balanced Decision Information Gain (NBDIG)** compares each group's hit rate with a random ranker that splits its top-K slots evenly across the two pools and reallocates unused slots. Matching both reference rates scores 0%. Perfect prediction scores 100%. Below-reference performance can yield negative scores.

<details>
<summary><strong>Evaluate your own rankings</strong></summary>

Use one CSV per city with one row per query. Set `--catalog-size` to the number of distinct POIs in the training split.

| Field | Definition |
| --- | --- |
| `rank` | One-based target rank. Use 0 for a miss at every requested K. |
| `visited_n` | Number of distinct catalog POIs visited by the user before the query. |
| `revisit` | 1 if the target was previously visited, 0 otherwise. |

The JSON output includes `rev` and `fst` for group accuracy, `NRDIG` and `NEDIG` for group-specific gains, and `NBDIG` for the combined score. These values are percentages. The reference rates `b_R` and `b_E` are probabilities.

</details>

## Prepare data

Use Python 3.10+ and install the [model dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

Follow the [LLM4POI dataset and preprocessing instructions](https://github.com/neolifer/LLM4POI#dataset-1). Place each city's files under `data/` using the city code below.

| Dataset | City code | Training POIs | Test queries |
| --- | :---: | ---: | ---: |
| New York City | `nyc` | 4,980 | 1,447 |
| Tokyo | `tky` | 7,832 | 7,079 |
| California | `ca` | 9,689 | 2,864 |

```text
data/
├── <city>/preprocessed/
│   ├── train_sample.csv
│   ├── validate_sample_with_traj.csv
│   └── test_sample_with_traj.csv
├── nyc/raw/
│   ├── NYC_train.csv
│   ├── NYC_val.csv
│   └── NYC_test.csv
└── ca/preprocessed/
    └── test_qa_pairs_kqt.txt
```

## Train and evaluate

Train either model on NYC. Each command selects checkpoints on the validation split and then evaluates the test split. All training and sampling use **seed 42**.

```bash
python -m dreampoi train dream nyc
python -m dreampoi train probe nyc
```

To evaluate saved checkpoints, use the same model and city.

```bash
python -m dreampoi evaluate dream nyc
python -m dreampoi evaluate probe nyc
```

| Option | Default | Use |
| --- | --- | --- |
| `--device` | `cpu` | Set to `cuda` for GPU execution. |
| `--data` | `data` | Directory containing the city folders. |
| `--out` | `runs` | Root directory for checkpoints and predictions. |
| `--variant` | `0` | Probe only. Use 0 for the full model or 1–10 for [feature ablations](dreampoi/probe.py). |

Each run saves checkpoints, `config.json`, `predictions.csv` and `metrics.json` under `runs/<city>/<model>/`. Predictions include the top 20 POI IDs and the target rank. Equal scores favor the smaller POI ID.

## Compare rankings

DREAM-POI produces two rankings from the same experts. The calibrated ranking uses the gate's estimated probability of a first visit. The second ranking adds a validation-selected offset δ to the log scores of unvisited POIs. This changes how the two pools interleave while preserving the order within each pool.

<p align="center">
  <img src="assets/exploration-tradeoff.png" width="680" alt="Arrows for NYC, Tokyo and California move toward higher first-visit accuracy and lower revisit accuracy when exploration bias is applied.">
  <br>
  <em>Figure 4 from the paper. Open markers show calibrated rankings. Filled markers show rankings with exploration bias.</em>
</p>

Compare the two columns in the same prediction file.

```bash
# Calibrated ranking (δ = 0)
python nbdig.py runs/nyc/dream/predictions.csv --catalog-size 4980 --rank-column calibrated_rank

# DREAM-POI with validation-selected δ
python nbdig.py runs/nyc/dream/predictions.csv --catalog-size 4980 --rank-column rank
```

## Code map

| Component | Source | Trainable parameters |
| --- | --- | ---: |
| MLP Probe | [Personal features and ablations](dreampoi/probe.py) | 3,073 |
| Revisit Expert | [Three branches](dreampoi/revisit.py) · [Training](dreampoi/train_revisit.py) | 11,395 |
| Exploration Expert | [Scorer](dreampoi/exploration.py) · [Collaborative features](dreampoi/population.py) | 3,713 |
| Behavior Gate | [First-visit probability](dreampoi/gate.py) | 2,945 |
| **DREAM-POI with MLP gate** | [Calibration and ranking](dreampoi/fusion.py) | **18,053** |

[Query construction](dreampoi/data.py) · [History features](dreampoi/personal.py) · [NBDIG evaluator](nbdig.py) · [CLI](dreampoi/__main__.py) · [Tests](tests/test_core.py)
