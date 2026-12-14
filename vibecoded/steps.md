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

**Status:** In progress — substeps 4.1 and 4.2 complete  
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
cannot supply a different graph's context. The optimizer/epoch loop has not
been added yet.
