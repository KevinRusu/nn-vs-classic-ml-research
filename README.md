# When Do Neural Networks Beat Classic Machine Learning?

Final project for ADEC7430 (Boston College, Fall 2026).

**Question:** At what training-set size does a neural network start to beat classic machine-learning models, and how does that crossover change as the data get harder?

**Data:** synthetic 28 × 28 grayscale images of circles, squares and triangles, generated in the notebook at three cumulative difficulty levels:

- **Easy:** random position and size
- **Medium:** easy + rotation
- **Hard:** medium + wobbly outlines + pixel noise

**Models (scikit-learn):** logistic regression, decision tree, random forest, k-nearest neighbors, and a one-hidden-layer MLP. Each is tuned with 5-fold cross-validation at training sizes of 100, 1,000, 10,000 and 50,000 images, with 3 seeds, and scored on a fixed test set of 5,000 images per level (180 runs).

## Main findings

- Against logistic regression, the MLP's crossover moves later as difficulty rises: it wins from 100 images (easy), 1,000 (medium) and 10,000 (hard).
- The MLP beats the decision tree everywhere and overtakes the random forest between 100 and 1,000 images.
- k-NN is the strongest model on the hard level at every size (95.1% vs. 89.7% for the MLP at 50,000 images).

## Follow-up: a larger neural network

After the first results, a larger MLP was tested as a robustness check: one layer of 392, 784 or 1,568 neurons, two layers (784, 392), or three layers (784, 392, 196), with the same tuning, seeds and test sets (36 extra runs). Only the MLP was redesigned, so these runs are kept separate from the main comparison.

- On the hard level with 50,000 images, accuracy rose from 89.7% to 92.0%, and all three seeds chose the three-layer network.
- k-NN stayed ahead there (95.1%), but its lead shrank from 5.4 to 3.0 percentage points.
- With 10,000 images or fewer on the hard level, there was no clear gain.

## Repository contents

| Path | What it is |
| --- | --- |
| `final.ipynb` | The whole project: data generator, checks, models, experiment loop, plots and tables |
| `results/experiment.csv` | One row per run (180 runs): test and CV accuracy, chosen hyperparameters, timings |
| `results/robustness.csv` | Re-tuning with wider grids (hard level, 50,000 images, seed 0) |
| `results/mlp_improved.csv` | The larger MLP (36 runs): same columns plus training epochs and all CV scores |
| `pyproject.toml`, `uv.lock` | Python 3.14 environment |

## How to run

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.
2. Open `final.ipynb` and select the `.venv` kernel.
3. Run the cells from top to bottom.

The long-running cells resume from the CSV files in `results/`: runs that are already saved are skipped, so rerunning the notebook only rebuilds the plots and tables. To redo the experiment from scratch, delete the CSV files first. The full experiment takes about 1.5 hours of tuning time on an M1 Max, the robustness check about 40 minutes, and the larger MLP about 4.5 hours. All seeds are fixed, so the results are reproducible.
