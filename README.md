# CS50 AI — Introduction to Artificial Intelligence with Python

> Complete, from-skeleton solutions to all twelve projects of Harvard's **CS50 AI** —
> search, logic, probabilistic inference, optimization, machine learning, a GTSRB
> traffic-sign CNN, and NLP (CFG parsing + BERT attention) — part of a
> [csdiy.wiki](https://csdiy.wiki/) full-catalog build.

![status](https://img.shields.io/badge/status-complete-brightgreen)
![language](https://img.shields.io/badge/Python-3.11-informational)
![license](https://img.shields.io/badge/license-MIT-blue)

## Overview

[CS50's Introduction to Artificial Intelligence with Python](https://cs50.harvard.edu/ai/)
explores the concepts and algorithms behind modern AI: graph search, adversarial
search, propositional logic, Bayesian networks, constraint satisfaction,
optimization, machine learning, neural networks, and natural language processing.
Each of the six weeks ships two programming projects. This repository implements
**all twelve** projects starting from the official CS50 skeletons — every `TODO`
and `raise NotImplementedError` is filled in with real, working code, and every
result below was measured by actually running it on CPU.

## Results (measured on Windows, CPU-only, 12-thread cap at 3 threads/build)

| Project | Topic | What it does | Result (measured) |
|---|---|---|---|
| degrees | Search | BFS shortest path in the movie-actor graph | 1 degree: Tom Cruise → Kevin Bacon (*A Few Good Men*) |
| tictactoe | Adversarial search | Minimax + alpha-beta, optimal play | AI never loses (unbeatable) |
| knights | Logic | Model-checking Knights & Knaves puzzles | All 4 puzzles solved correctly |
| minesweeper | Logic | Knowledge-base inference agent | Makes safe inferences, flags mines |
| pagerank | Uncertainty | Sampling + iterative PageRank | corpus0 converges (e.g. 2.html ≈ 0.429) |
| heredity | Uncertainty | Bayesian network, joint probability | Exact posteriors per person (sums to 1) |
| crossword | Optimization | CSP: node/arc consistency + backtracking | Solves structure0/1/2 fully |
| **shopping** | Learning | k-NN (k=1) purchase-intent classifier | **~91% specificity, ~39% sensitivity** |
| **nim** | Learning | Q-learning self-play (10k games) | **100% win vs random** (baseline 49.5%) |
| **traffic** | Neural nets | GTSRB traffic-sign **CNN** (TF/Keras) | **98.1% test accuracy** (26,640 imgs, 43 classes) |
| **parser** | Language | NLTK context-free grammar NP chunking | Parses all 10 sentences, 0 failures |
| **attention** | Language | BERT masked-word prediction + attention | Sensible fills; 144 attention diagrams |

The five bold rows are the projects completed in this final build; the rest were
completed earlier in the same repo.

![GTSRB CNN training curves](results/traffic_accuracy.png)

*Traffic-sign CNN training/validation accuracy and loss over 10 epochs (final test accuracy 0.981).*

## Implemented assignments

- [x] **degrees** — breadth-first search over the IMDb actor/movie graph
- [x] **tictactoe** — minimax with alpha-beta pruning (optimal, unbeatable)
- [x] **knights** — propositional logic + model checking for logic puzzles
- [x] **minesweeper** — logical-inference Minesweeper agent
- [x] **pagerank** — random-surfer sampling and iterative PageRank
- [x] **heredity** — Bayesian network for gene/trait joint probabilities
- [x] **crossword** — constraint satisfaction (AC-3 + backtracking search)
- [x] **shopping** — scikit-learn k-nearest-neighbor classifier (k = 1)
- [x] **nim** — reinforcement learning (Q-learning) via self-play
- [x] **traffic** — convolutional neural network on the GTSRB dataset
- [x] **parser** — NLTK CFG parser with noun-phrase chunking
- [x] **attention** — BERT masked language modeling + self-attention visualization

## Project structure

```
cs50-ai/
├── degrees/  tictactoe/         # Week 0 — Search
├── knights/  minesweeper/       # Week 1 — Knowledge
├── pagerank/ heredity/          # Week 2 — Uncertainty
├── crossword/                   # Week 3 — Optimization
├── shopping/ nim/               # Week 4 — Learning
├── traffic/                     # Week 5 — Neural Networks
├── parser/   attention/         # Week 6 — Language
├── results/                     # Measured outputs, logs, figures, diagrams
├── requirements.txt             # Aggregate dependencies
└── LICENSE                      # MIT (our implementation code only)
```

## How to run

```bash
# Python 3.11. This build reused the shared csdiy env:
#   D:\Project\_csdiy\.venv-ml\Scripts\python.exe
# Or install the aggregate deps into any venv:
python -m pip install -r requirements.txt

# Set a modest thread cap on CPU-only machines:
export OMP_NUM_THREADS=3            # (Windows PowerShell: $env:OMP_NUM_THREADS=3)

# --- Learning ---
cd shopping && python shopping.py shopping.csv
cd nim      && python evaluate.py 10000 2000        # train + beat random baseline
cd nim      && python play.py                       # play a human game vs the AI

# --- Neural Networks (traffic) ---
cd traffic
python download_data.py                             # fetches gtsrb.zip (gitignored)
python train_report.py gtsrb                        # per-epoch log + figure
python traffic.py gtsrb model.keras                 # graded script (saves a model)

# --- Language ---
cd parser    && python parser.py sentences/1.txt
cd attention && echo "We turned through a small [MASK]." | python mask.py
```

First-time NLTK use downloads the `punkt`/`punkt_tab` tokenizer; the attention
project downloads `bert-base-uncased` (~440 MB) on first run.

## Verification

Every reported number comes from a real run captured under `results/`:

- **shopping** — `results/shopping.txt`: k-NN correct/incorrect counts, true-positive
  and true-negative rates.
- **nim** — `results/nim.txt`: Q-learning trains 10k self-play games (2,375 learned
  state-action Q-values) and wins **100%** of 2,000 games versus a random opponent,
  against a **49.5%** random-vs-random baseline.
- **traffic** — `results/traffic.txt` (per-epoch train/val accuracy+loss) and
  `results/traffic_accuracy.png`: **98.1%** held-out test accuracy over 26,640
  images across 43 sign classes.
- **parser** — `results/parser.txt`: parse trees + noun-phrase chunks for all 10
  sample sentences, **0 parse failures**.
- **attention** — `results/attention.txt` (top-3 mask fills) and
  `results/attention/`: two documented attention heads
  (Layer 4 Head 10 = determiner→noun, Layer 7 Head 6 = preposition→object),
  with saved self-attention diagrams. See `attention/analysis.md`.
- Earlier projects: `results/{degrees_*,tictactoe_verify,knights,minesweeper_verify,pagerank,heredity,crossword}.txt` and crossword figures.

## Tech stack

Python 3.11 · scikit-learn (k-NN) · TensorFlow/Keras 3 (CNN) · PyTorch +
Hugging Face Transformers (BERT) · NLTK (CFG parsing) · OpenCV (image loading) ·
NumPy · Matplotlib · Pillow.

### Note on the `attention` substitution

The CS50 skeleton uses `tensorflow` and `TFBertForMaskedLM`. Hugging Face
`transformers` >= 5 **removed all TensorFlow (`TF*`) model classes**, so the
original import no longer works on a current install. `attention/mask.py` therefore
loads the **same** pre-trained model (`bert-base-uncased`, 12 layers x 12 heads)
through the PyTorch `BertForMaskedLM` class (with `attn_implementation="eager"` so
per-head attention weights are exposed). Predictions and attention diagrams are
identical in intent; this is documented inline in the source.

## Key ideas / what I learned

- **Search & games:** BFS for unweighted shortest paths; minimax with alpha-beta
  pruning yields provably optimal, unbeatable play.
- **Logic & uncertainty:** encoding puzzles as propositional knowledge bases;
  Bayesian networks give exact posteriors; PageRank as a stationary distribution.
- **Optimization:** framing a crossword as a CSP and solving with node/arc
  consistency (AC-3) plus backtracking.
- **Machine learning:** a k-NN baseline exposes the class-imbalance trade-off
  (high specificity, low sensitivity) on purchase data.
- **Reinforcement learning:** tabular Q-learning with an epsilon-greedy policy
  learns optimal Nim play purely from self-play reward signals.
- **Deep learning:** a small CNN reaches 98% on 43-class traffic-sign recognition;
  in-model input rescaling is essential for stable training on raw pixels.
- **NLP:** a hand-written context-free grammar chunks noun phrases; BERT's
  self-attention heads specialize into interpretable syntactic relations.

## Credits & license

Based on the projects of **CS50's Introduction to Artificial Intelligence with
Python** by David J. Malan, Brian Yu, and Harvard University / CS50. This
repository is an independent educational reimplementation; all course materials,
specifications, and datasets (GTSRB, IMDb subsets) belong to their original
authors. Original code in this repo is released under the [MIT License](LICENSE).
