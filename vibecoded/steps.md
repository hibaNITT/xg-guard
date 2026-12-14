# XG-Guard learning log

We are building a standalone tutorial in `vibecoded/`. The source datasets
have been copied into `vibecoded/datasets_local/` and
`vibecoded/datasets_online/`. The current tutorial uses the local datasets;
online agent-running evaluation is outside the current steps and this
tutorial does not call an LLM API.

We work on one file at a time. Each step explains what the code does and why
it is needed. Before starting another step, I will explain why it comes next
and ask whether you want to continue. Only completed steps and the current
step are listed here; future steps will be added when we reach them.

## Step 1 — Load and inspect records

**Status:** Complete  
**File:** `data.py`

### What we built

- Map an experiment name to its local train and test JSON files.
- Read a graph record and put each agent's message at its agent index.
- Check that graph matrices are square and messages/attacker indices refer to
  valid agents.
- Convert an adjacency matrix to source and target edge lists for a graph
  model.

### Why this comes first

The model must know which message and graph node belong to each agent. If
messages are in a different order from the graph or labels, later model
results are meaningless. Checking the data first isolates data-format bugs
from model bugs.

### What we verified

The reader loaded examples from all six local experiments. Each checked
example had eight agents, and each local test example had four graph layouts:
`random`, `chain`, `tree`, and `star`. The MA-CSQA split contains 800 training
records and 60 local test records.

## Step 2 — Embed message text


Using the isolated Python 3.12 environment and the real Sentence Transformers model, one MA-CSQA graph produced sentence vectors of shape (8, 384) and eight token sequences, each with 384 features per token. This confirms the feature module preserves the eight agent nodes and returns both text levels the next module needs.

**Status:** Complete; real encoder verified on one graph.  
**File:** `features.py`

### What this file does

- Gather messages in agent order from the `GraphRecord` objects made in Step 1.
- Use Sentence Transformers' `all-MiniLM-L6-v2` model to create one fixed-size
  sentence vector per message.
- Also keep token-level vectors so later code can inspect fine-grained parts
  of each message.
- Regroup the flattened outputs, preserving which vectors belong to each
  conversation graph.

### Why this step matters

A graph model cannot directly calculate with raw text. Sentence vectors give
it a compact representation for each agent; token vectors preserve
word-level detail for XG-Guard's second scoring level.

### Current checkpoint

The isolated environment in `.venv/` uses the documented versions listed in
[`requirements.txt`](./requirements.txt). A real MA-CSQA training record
produced sentence vectors with shape `(8, 384)` and eight token sequences;
each token sequence has shape `(number_of_tokens, 384)`. Syntax, regrouping,
and real model encoding have now been verified.

## Step 3 — Build the graph-context model

**Status:** Complete; synthetic and real graph runs verified.  
**File:** `model.py`

### Why this comes next

Step 1 gave us the communication edges, and Step 2 gave us sentence and token
vectors. The model combines them so each agent's representation can include
information from connected agents.

### What we are doing

Use PyTorch Geometric's `GCNConv` layers to transform sentence features and
token summaries, preserve each agent's original features with residual
connections, and average node features into graph-level contexts. These
contexts will later support anomaly scoring and unsupervised training.

### What we verified

PyTorch Geometric 2.6.1 is installed in `.venv/`. A synthetic three-node
graph verified variable-length token sequences and gradients through both
GCN layers. An MA-CSQA training graph produced eight contextualized nodes
with shape `(8, 384)`, 42 directed edges, and sentence/token context vectors
of shape `(384,)`.

## Step 4 — Train without attacker labels

**Status:** Complete; all three substeps verified  
**File:** `train.py`

### How the datasets are used

For the selected experiment, training reads only its JSON file in
`datasets_local/` whose name ends in `local_train_dataset.json`. For MA-CSQA
that split contains 800 graph-dialogue records. Each record contributes its
first-round agent messages and its training adjacency matrix. The text is
embedded using Step 2, and the adjacency is converted to the edge format used
by Step 3.

The training module does not use attacker indices, local test records, or
`datasets_online/`. Attacker labels are kept for evaluation later; the
training signal will instead compare a graph with its own context and a
context shuffled from another graph, as in the official training loop.

### Substep 4.1 — Prepare training graphs (complete)

Create one model input per conversation containing sentence vectors, token
vectors, and `edge_index`.

We tested two MA-CSQA training records with the real encoder. Each graph had
eight sentence vectors of shape `(8, 384)`, eight token sequences, and an
edge-index tensor with shape `[2, edges]`. The resulting `TrainingGraph`
intentionally has no `attacker_indices` field. This keeps data preparation
separate from the learning objective.

### Substep 4.2 — Define the self-supervised loss (complete)

`contrastive_batch_loss` compares each graph's node features with its own
sentence/token contexts and with contexts rotated from another graph in the
batch. Matching contexts receive target `0`; mismatched contexts receive
target `1`. These are generated context-pair labels, not attacker labels.
`alpha` controls the weight of the mismatched-context loss.

The loss passed a real two-graph forward/backward check: it was finite and
both GCN paths received gradients. A one-graph batch is rejected because it
cannot supply a different graph's context.

### Substep 4.3 — Update weights and save a checkpoint (complete)

`train_one_epoch` shuffles graph indices into batches, obtains graph
encodings, computes the loss, backpropagates, and calls the optimizer. A
single-item last batch is merged into the previous batch so every negative
context comes from a different graph. `train_model` repeats this for each
epoch and saves the weights and training settings.

We ran one epoch on four MA-CSQA records with batch size two. It completed
with finite loss, wrote a checkpoint, and that checkpoint loaded back into
the model. The run is a pipeline smoke test, not a meaningful performance
result. The checkpoint is kept under the ignored `artifacts/` directory.
Use `--limit 0 --epochs 20 --batch-size 8` to train on the complete MA-CSQA
training split with the main optimizer settings used by the official script.

# to test it

vibecoded/.venv/bin/python -m vibecoded.train --experiment MA-CSQA --limit 4 --epochs 1 --batch-size 2

This selects four records from vibecoded/datasets_local/MA_CSQA_local_train_dataset.json. It uses their first-round messages and training adjacency matrices; TrainingGraph deliberately has no attacker labels. Each minibatch needs at least two records so the shuffled-context loss has a real negative. The run encodes the messages, runs both GCN paths, computes thepositive/mismatched context loss, updates weights, and saves a checkpoint under vibecoded/artifacts/ (ignored by Git). I verified the four-record, one-epoch run and loaded its checkpoint back into the model. The saved loss is only a smoke test, not a result to report.

For the full local training split, use --limit 0 --epochs 20 --batch-size 8; this uses all 800 MA-CSQA training records with the official loop's main settings. We have not started evaluation. 


You ran a training smoke test, not a test of whether XG-Guard detects attackers.

The command trained on the first 4 records from the MA-CSQA training split, using their agent messages and communication graphs. With a batch size of 2, that was 2 batches and 2 optimizer updates for one epoch. Attacker labels and the test split were not used.

The run printed loss: 0.7463. That is the training objective’s value—not an accuracy or detection score. It tells us the training code completed and calculated a loss; by itself, it doesn’t tell us whether the model identifies attackers well.

The artifact at MA-CSQA_seed3701.pt contains the model weights and run configuration. I verified it records limit=4, epochs=1, and batch_size=2, and loads back into the model.

At this point in the notes, detection evaluation had not been run yet. Step 5
below records the subsequent local test evaluation.

## Step 5 — Evaluate attacker rankings

**Status:** Complete; all four substeps verified  
**File:** `evaluate.py`

### Why evaluation is separate from training

Training used only local training records and did not expose attacker labels
to the loss. Evaluation now reads the corresponding local test split and
turns each test record's `attacker_indices` into binary per-agent labels.
Those labels are used only to compare predictions with known attackers.

For each dialogue, we will reuse its message embeddings and test its graph
under the four supplied layouts: `random`, `chain`, `tree`, and `star`.
`datasets_online/` is not used here; that data supports the live-agent
experiments, which can require API calls.

### Substep 5.1 — Prepare labeled test graphs (complete)

`prepare_test_graphs` reads the selected experiment's local test split,
encodes each conversation once, converts attacker indices into one binary
label per agent, and builds four edge lists for each conversation. We checked
two MA-CSQA test records: each had eight 384-dimensional sentence vectors,
three attacker labels, and valid edge lists for all four topologies.

The existing checkpoint was trained on only four training records for one
epoch. It can help us verify that evaluation code runs, but any metrics from
it are only a pipeline smoke test, not meaningful model performance.

### Substep 5.2 — Load the model and score agents (complete)

`load_model` reads the saved weights and rejects a checkpoint for a different
experiment. `score_test_graphs` runs every test conversation once per
topology, using the same message embeddings and changing only the edge list.
It returns one fused anomaly score per agent; higher values indicate less
alignment with that graph's context. The metric calculation is a separate
substep.

The saved MA-CSQA smoke-test checkpoint produced finite scores for two test
graphs in all four topologies, with the expected eight scores per graph. A
checkpoint/experiment mismatch is rejected.

### Substep 5.3 — Calculate ranking metrics (complete)

`calculate_metrics` calculates AUROC and average precision for each test
conversation, then averages those values separately for each topology. This
is a macro-average over graphs, matching the official offline test's
per-graph averaging. AUROC measures attacker/normal ranking (0.5 is chance;
1.0 is perfect). Average precision summarizes precision as we move down the
ranked list; it depends on how many attackers are in each graph.

On two MA-CSQA test graphs and the four-record, one-epoch checkpoint, the
smoke-test AUROC values were 0.7000 (random), 0.7667 (chain), 0.8667 (tree),
and 0.8333 (star). These small-subset values only prove metrics can be
computed; they must not be interpreted as model performance. The helper also
rejects a graph with only one label class because its AUROC is undefined.

### Substep 5.4 — Run and save evaluation (complete)

Run the evaluator from the repository root:

```bash
vibecoded/.venv/bin/python -m vibecoded.evaluate \
  --experiment MA-CSQA \
  --limit 2 \
  --embedding-batch-size 8
```

The command loads the matching checkpoint, evaluates each selected local test
graph on all four topologies, prints the metrics, and saves JSON under
`vibecoded/artifacts/`. Omitting `--limit 2` evaluates the full local test
split. The two-graph run completed and its JSON was validated. These metrics
are still only a smoke test because the checkpoint was trained on four
training graphs for one epoch.