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

## Repository contents

| Path | What it is |
| --- | --- |
| `final.ipynb` | The whole project: data generator, checks, models, experiment loop, plots and tables |
| `results/experiment.csv` | One row per run (180 runs): test and CV accuracy, chosen hyperparameters, timings |
| `results/robustness.csv` | Re-tuning with wider grids (hard level, 50,000 images, seed 0) |
| `pyproject.toml`, `uv.lock` | Python 3.14 environment |

## How to run

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.
2. Open `final.ipynb` and select the `.venv` kernel.
3. Run the cells from top to bottom.

The experiment cell resumes from `results/experiment.csv`: runs that are already saved are skipped, so rerunning the notebook only rebuilds the plots and tables. To redo the experiment from scratch, delete the CSV first. The full experiment takes about 1.5 hours of tuning time on an M1 Max, and the robustness check about 40 minutes. All seeds are fixed, so the results are reproducible.
