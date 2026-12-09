# Does Compute Buy Accuracy?
### Cost-Ordered Temporal Link Prediction Under Exhaustive Evaluation

Pierre-Paul Cavallera, Moncef Garouani, Franck Ravat, Jiefu Song

IRIT-CNRS (UMR 5505), Université Toulouse Capitole, Toulouse, France
`pierre-paul.cavallera@irit.fr`

---

## Abstract

Progress in temporal link prediction is hard to attribute, because evaluation
protocols often introduce more variance than the architectures compared. We
remove negative sampling: on eight datasets admitting a dense adjacency matrix,
we score every candidate pair in the evaluation window, and evaluate 19
predictors grouped into four tiers of compute cost against wall-clock time. We
also split pairs into four strata, separating pairs that recur from new pairs
between nodes already seen. Accuracy follows the information a predictor reads,
not its compute. Under average precision, a CPU-trained logistic regression
over twelve hand-crafted features beats every deep baseline we trained on each
of the eight datasets (0.6090 against 0.52 on email-Enron), though its margin
over a closed-form recency model is thin and the deep models recover under AUC.
On pairs involving an unseen node, we make explicit a simple but often
overlooked fact: any score built only from quantities shared by the two
endpoints is constant there, so its AUC is 0.50 by construction, and only
per-endpoint features can do better. A spectral block prior designed to supply
such features beats a shuffled partition when used alone, but adds nothing to
the twelve features, as two null baselines fixed before measuring show.

---

## Running the code

### Environnement Setup

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .   # 15 models
.venv/bin/python -m pip install torch==2.15.0                   # + the 4 deep
```



### Run the project

```bash
# The orchestrator -- the only thing that runs the pipeline end to end.
.venv/bin/python -m tpred.panel                      # 8 datasets, all 19 models
.venv/bin/python -m tpred.panel --chrono             # + the two timing columns
.venv/bin/python -m tpred.panel --markdown           # per-tier medians
.venv/bin/python -m tpred.panel --families free,recency --no-gpu

# Verification harness -- this project's substitute for a test suite.
.venv/bin/python -m tpred.verification [step0|...|step5|all]
```



---

## Data & Reesuts

**List of the datasets** 

| dataset | n | m | pairs scored | span | source |
|---|---:|---:|---:|---:|---|
| `email-Enron` | 143 | 28 867 | 10 153 | 3.6 y | simplicial |
| `contact-high-school` | 327 | 189 928 | 53 301 | 4.2 d | simplicial |
| `email-Eu-core` | 986 | 332 334 | 485 605 | 2.2 y | SNAP |
| `CollegeMsg` | 1 899 | 59 835 | 1 802 151 | 194 d | SNAP |
| `lastfm` † | 1 980 | 1 293 103 | 980 000 | 4.3 y | CTDG |
| `bitcoinotc` | 5 881 | 35 592 | 17 290 140 | 5.2 y | SNAP |
| `mooc` † | 7 144 | 411 749 | 683 559 | 30 d | CTDG |
| `tgbl-wiki` † | 9 227 | 157 474 | 8 227 000 | 31 d | TGB |


Download them and place the two trees at the
repository root, as `data/`.

Sources: JODIE and SNAP
(<http://snap.stanford.edu/jodie/>), TGB (<https://tgb.complexdatalab.com>),
timestamped simplices (<https://www.cs.cornell.edu/~arb/data/>).

Datasets and results available at : <https://drive.google.com/drive/folders/1NsGosc2dPg0Ac6AJqSXtbE7_MxGr_xxs?usp=drive_link>


## Machine

All experiments run on a single host: **22 cores, 62 GB RAM, RTX 2000 Ada
(8 GB)**, Python 3.14, torch 2.15.0+cu132 on Linux 6.18.


