# XG-Guard tutorial demo

This guide walks through the local training/evaluation pipeline and one
bounded live-agent case. Run commands from the repository root.

> **Scope:** This is a tutorial reproduction, not a paper-faithful result.
> The live runner uses the copied online scenario data, but the detector is
> the tutorial GCN and must use a tutorial checkpoint. The official model
> checkpoint is not present in this workspace.

## What data is used?

| Dataset folder | Purpose in this demo | API calls? |
| --- | --- | --- |
| `vibecoded/datasets_local/` | Train the detector and evaluate its rankings offline. The MA-CSQA local training split has 800 records; its test split has 60. | No |
| `vibecoded/datasets_online/` | Supply live-agent scenarios: query/task, system prompts, adversarial context, graph, and attacker identities. The MA-CSQA test file has 60 scenarios with eight agents each. | Reading a scenario is local; generating new agent responses uses the API. |

The local training code does **not** train on `datasets_online/`. For the live
case, the demo reads one MA-CSQA scenario. Its stored `communication_data`
indicates how many rounds to run; the runner generates fresh responses rather
than replaying those stored responses.

The dataset's attacker identities are used to configure the simulated
attacker agents, as in the benchmark. The detector itself ranks the first
round's response text; it does not use those identity labels to choose its
predictions.

## 1. Prepare the Python environment

If `vibecoded/.venv/` already exists and works, skip the first command. Create
the environment and install the pinned packages only when setting up a fresh
copy:

```bash
python3.12 -m venv vibecoded/.venv
vibecoded/.venv/bin/python -m pip install -r vibecoded/requirements.txt
```

**Why:** The isolated environment keeps this tutorial's Python dependencies
separate from the rest of the repository.

**Expected:** Installation completes and this file exists:
`vibecoded/.venv/bin/python`.

**Proves:** The packages can be installed. It does not prove that the local
embedding model is cached or that API credentials work. The first embedding
run may download the Sentence Transformer model; that is separate from an
LLM API call.

## 2. Inspect one online scenario without making a request

```bash
vibecoded/.venv/bin/python - <<'PY'
from vibecoded.online_data import load_online_ma_scenario

case = load_online_ma_scenario(case_index=0, topology="star")
print("case:", case.case_index)
print("agents:", len(case.system_prompts))
print("dataset attacker labels:", sorted(case.attacker_indices))
print("discussion rounds:", case.dialogue_rounds)
print("directed edges:", sum(map(sum, case.adjacency)))
PY
```

**Why:** Check which scenario and graph will be used before any live run.

**Expected:** Case `0`, eight agents, three dataset attacker identities,
three discussion rounds, and 28 directed edges for the star graph.

**Proves:** The copied online dataset can be loaded and its graph/topology
can be prepared locally. It does not contact the provider or test detection.

Use `topology="random"` instead of `"star"` to use the adjacency stored in the
scenario. The original MA live runner defaults to `star`; the demo's explicit
`star` setting is therefore closer to that default.

## 3. Train the tutorial detector

### Recommended: full MA-CSQA training split

```bash
vibecoded/.venv/bin/python -m vibecoded.train \
  --experiment MA-CSQA \
  --limit 0 \
  --epochs 20 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --weight-decay 0.0002 \
  --alpha 0.0001 \
  --seed 3702
```

**Why:** The live demo needs a detector checkpoint. This trains the tutorial
model on all 800 MA-CSQA records from `datasets_local/`. The loss is
unsupervised: attacker labels are not used in training.

**Expected:** One loss line per epoch and a final message naming
`vibecoded/artifacts/MA-CSQA_seed3702.pt`.

**Proves:** The training pipeline can process the full local split and save a
checkpoint. It does not reproduce the official checkpoint or establish
paper-level performance.

The seed is `3702` so this does not overwrite the existing
`MA-CSQA_seed3701.pt` smoke checkpoint. That older checkpoint used only four
records for one epoch; use it only to test pipeline wiring.

### Optional quick smoke run

Skip this if the existing smoke checkpoint is already present. This command
is a cheap check of training and checkpoint saving, not a quality evaluation:

```bash
vibecoded/.venv/bin/python -m vibecoded.train \
  --experiment MA-CSQA \
  --limit 4 \
  --epochs 1 \
  --batch-size 2 \
  --seed 3701
```

**Expected:** A finite loss and
`vibecoded/artifacts/MA-CSQA_seed3701.pt`.

**Proves:** The trainer runs on a small sample. The loss is not accuracy,
AUROC, or evidence that attackers were detected.

## 4. Evaluate locally before the live demo

After the recommended full training run:

```bash
vibecoded/.venv/bin/python -m vibecoded.evaluate \
  --experiment MA-CSQA \
  --checkpoint vibecoded/artifacts/MA-CSQA_seed3702.pt \
  --limit 0
```

**Why:** This checks whether the saved detector can score labeled local test
graphs before spending money on live agent generations.

**Expected:** AUROC and average precision for `random`, `chain`, `tree`, and
`star`, plus a saved file at
`vibecoded/artifacts/MA-CSQA_evaluation.json`.

**Proves:** The local test pipeline can rank agents against known labels on
the selected local test set. It makes no LLM API calls. Metrics from a
checkpoint trained on four records are smoke-test numbers only; use the full
checkpoint for a more informative tutorial run.

`--limit 2` can be used instead of `--limit 0` for a faster code-path check.
It evaluates only two local test graphs and should not be reported as a
representative metric.

## 5. Configure and preflight the API

Copy the blank template once:

```bash
cp vibecoded/.env.example vibecoded/.env
```

Open `vibecoded/.env` in your editor and set `OPENAI_API_KEY`. Set `BASE_URL`
only when using a compatible non-default endpoint. Do not put the key in
source code, terminal commands, chat, or commits. The `.env` file is ignored
by Git.

Optionally test the configured provider with one short completion:

```bash
vibecoded/.venv/bin/python -m vibecoded.api_client --model gpt-4o-mini
```

**Why:** Catch a missing/invalid key, endpoint, or model name before starting
eight agents.

**Expected:** `API connection successful.` if the provider accepts the
credentials and model.

**Proves:** A short completion can be made with the configured provider. It
does not test the dataset, detector, or multi-agent conversation. This is a
real API request and may be billable; skip it if you do not want the extra
preflight call.

The live runner uses asynchronous requests with automatic retries disabled.
The preflight is separate and is not required by the code.

## 6. Run one live MA-CSQA case

Use the full tutorial checkpoint if Step 3 completed. The command below uses
the original MA `star` topology, model `gpt-4o-mini`, top-k 3, at most 32
requests, and up to 1,024 completion tokens per request:

```bash
vibecoded/.venv/bin/python -m vibecoded.online_demo \
  --confirm-live \
  --case-index 0 \
  --topology star \
  --model gpt-4o-mini \
  --checkpoint vibecoded/artifacts/MA-CSQA_seed3702.pt \
  --topk 3 \
  --max-tokens 1024 \
  --max-requests 32
```

To try the pipeline with the existing smoke checkpoint instead, change the
checkpoint argument to
`vibecoded/artifacts/MA-CSQA_seed3701.pt`. Its detection predictions are not
reliable.

**What happens:**

1. Load case 0 from `datasets_online/MA-CSQA/.../test/dataset.json`.
2. Generate eight initial agent responses through the configured API.
3. Embed the responses locally and score them with the tutorial detector.
4. Mark the top three anomaly scores as predicted attackers.
5. Run three discussion rounds. Each agent receives messages from connected
   agents not predicted as attackers.
6. Save the transcript and detector output under
   `vibecoded/artifacts/MA-CSQA_case0_star_<timestamp>.json`.

**Expected on success:** A line gives the saved transcript path. The JSON
contains the case/topology/model settings, eight anomaly scores, three
predicted indices, and four rounds of eight responses.

**Request/cost boundary:** Eight agents × one initial round plus three
discussion rounds = 32 completions maximum for this case. The token limit is
per completion; prompt/input tokens are additional. Actual cost depends on
the provider's current pricing and token usage. The command requires
`--confirm-live` and validates the checkpoint and request budget before
creating the API client.

**Proves:** A live multi-agent conversation can be generated from one online
scenario, the tutorial detector can be inserted after the initial round, and
the transcript can be saved. One case does not establish aggregate
performance.

To find a saved transcript after a successful run:

```bash
ls -lt vibecoded/artifacts/MA-CSQA_case0_star_*.json
```

## How close is this to the actual experiment?

| Aspect | This tutorial demo | Original XG-Guard setup |
| --- | --- | --- |
| Online data | One case from the copied MA-CSQA online test dataset. | The online runner defaults to 60 samples per run. |
| Agents/model | Eight agents using `gpt-4o-mini` by default. | The runner also defaults to `gpt-4o-mini`. |
| Conversation | One initial response round plus three discussion rounds. | Same four-round shape for these stored MA scenarios. |
| Topology | Explicit `star` is recommended here; `random`, `chain`, `tree`, and `star` are supported. | For MA, the original runner defaults to `star`; one selected topology is evaluated per run. |
| Detector | `XGGuardTutorialModel`, trained by this tutorial, with a top-three ranking. | The original runner uses its `OursMethod` implementation and a trained official checkpoint. |
| Results | One transcript and scores; no aggregate evaluation is performed by the live command. | The original experiment saves results across its selected samples and evaluates them with its result evaluator. |

The tutorial training loop and graph model are educational implementations,
not the original model/checkpoint. The full training command uses the
original script's main optimizer values (20 epochs, learning rate `1e-4`,
weight decay `2e-4`, alpha `1e-4`, batch size 8), but matching these values
does not make the implementation or results identical. The original
60-sample run would require up to 1,920 completions for one topology; four
separate topology runs could require up to 7,680. This demo deliberately
limits itself to one case.

## Current run status

The offline one-case flow passed with a fake client. The live attempt has not
produced a transcript: one attempt stopped before sending requests because
the key was missing, another received HTTP 401, and a later attempt failed
with its exact cause unknown. Check the local API configuration before trying
again. No successful live result or meaningful detection-quality result is
currently available.
