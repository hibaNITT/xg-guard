"""Prepare and evaluate local test graphs with a trained tutorial checkpoint."""

# difference between evaluate.py and train.py is that evaluate.py loads the test records and encodes them once, while train.py encodes the training records in each epoch.
# why do we need both? because we want to evaluate the model on the test set after training, and we don't want to encode the test records in each epoch, which would be inefficient.

# why to have a localdataset and online dataset then? 
# because we want to be able to evaluate the model on a local test set, but also have access to a larger online dataset for training.

# when will we start using the online dataset and use actuall llms and connect the apis ? 


import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score, roc_auc_score



from vibecoded.data import (
    EXPERIMENT_FILES,
    TOPOLOGIES,
    edge_index_from_adjacency,
    load_records,
)
from vibecoded.features import DEFAULT_MODEL, EncodedRecord, encode_records
from vibecoded.model import GraphEncoding, XGGuardTutorialModel


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"




# A test graph represents a single local test conversation with its associated labels and topologies.
@dataclass
class TestGraph:
    """One local test conversation, with labels and each test topology."""

    sentence_vectors: torch.Tensor
    token_vectors: list[torch.Tensor]
    labels: torch.Tensor
    edge_indices: dict[str, torch.Tensor]


@dataclass
class TopologyPrediction:
    """Ground-truth labels and anomaly scores for one test conversation."""

    labels: torch.Tensor
    scores: torch.Tensor




# Prepare a list of test graphs from the local test dataset.
def prepare_test_graphs(
    experiment: str,
    limit: int = 0,
    device: str = "cpu",
    model_name: str = DEFAULT_MODEL,
    embedding_batch_size: int = 32,
) -> list[TestGraph]:


    
    """Load labeled local test records and encode their messages once."""

    # Load the local test records for the given experiment.
    records = load_records(experiment, split="test", limit=limit)
    if not records:
        raise ValueError(f"No test records found for {experiment}")


# Encode the messages in the test records to get their sentence and token vectors.
    features: list[EncodedRecord] = encode_records(
        records,
        device=device,
        model_name=model_name,
        batch_size=embedding_batch_size,
    )


# Create a TestGraph for each record, with its labels and edge indices for each topology.
    test_graphs = []
    for record, feature in zip(records, features, strict=True):
        labels = torch.tensor(
            [int(agent_index in record.attacker_indices) for agent_index in range(len(record.messages))],
            dtype=torch.long,
        )
        edge_indices = {
            topology: torch.tensor(
                edge_index_from_adjacency(record.topologies[topology]),
                dtype=torch.long,
            )
            for topology in TOPOLOGIES
        }
        test_graphs.append(
            TestGraph(
                sentence_vectors=feature.sentence_vectors,
                token_vectors=feature.token_vectors,
                labels=labels,
                edge_indices=edge_indices,
            )
        )
    return test_graphs


# Load a trained tutorial model checkpoint and verify it belongs to the given experiment.
# why are we doing this? because we want to make sure that the checkpoint we are loading is for the same experiment that we are evaluating on, otherwise the model may not perform well on the test set.

# what are we loading? we are loading the model state dict, which contains the weights of the model, and the feature dimension, which is needed to create a new model instance. we are also loading the experiment name, which is used to verify that the checkpoint belongs to the same experiment that we are evaluating on.
def load_model(
    checkpoint_path: Path, experiment: str, device: str = "cpu"
) -> XGGuardTutorialModel:
    """Load a tutorial checkpoint and verify it belongs to this experiment."""
    device_obj = torch.device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device_obj,
        weights_only=True,
    )
    return _model_from_checkpoint(checkpoint, experiment, device_obj)


def _model_from_checkpoint(
    checkpoint: dict, experiment: str, device: torch.device
) -> XGGuardTutorialModel:
    if checkpoint["experiment"] != experiment:
        raise ValueError(
            f"Checkpoint is for {checkpoint['experiment']}, not {experiment}"
        )

    model = XGGuardTutorialModel(checkpoint["feature_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _scores_from_encoding(encoding: GraphEncoding) -> torch.Tensor:
    """Fuse sentence and token anomaly scores, higher meaning less typical."""
    sentence_scores = -(encoding.sentence_nodes @ encoding.sentence_context)
    token_scores = torch.stack(
        [
            -(tokens @ encoding.token_context).mean()
            for tokens in encoding.enriched_tokens
        ]
    )

    if sentence_scores.shape != token_scores.shape:
        raise ValueError("Sentence and token scores must have matching shapes")
    if sentence_scores.numel() < 2:
        raise ValueError("Scoring requires at least two agents")

    sentence_scores = (
        sentence_scores - sentence_scores.mean()
    ) / sentence_scores.std().clamp_min(1e-8)
    token_scores = (
        token_scores - token_scores.mean()
    ) / token_scores.std().clamp_min(1e-8)
    coupling = (sentence_scores * token_scores).mean()
    return sentence_scores + coupling * token_scores


def score_test_graphs(
    model: XGGuardTutorialModel,
    graphs: list[TestGraph],
    device: str = "cpu",
) -> dict[str, list[TopologyPrediction]]:
    """Return one anomaly score per agent for each graph topology."""
    if not graphs:
        raise ValueError("Cannot score an empty test set")

    device_obj = torch.device(device)
    predictions: dict[str, list[TopologyPrediction]] = {
        topology: [] for topology in TOPOLOGIES
    }
    model.eval()
    with torch.inference_mode():
        for graph in graphs:
            sentence_vectors = graph.sentence_vectors.to(device_obj)
            token_vectors = [tokens.to(device_obj) for tokens in graph.token_vectors]
            labels = graph.labels.cpu()
            for topology in TOPOLOGIES:
                encoding = model.encode_graph(
                    sentence_vectors,
                    token_vectors,
                    graph.edge_indices[topology].to(device_obj),
                )
                predictions[topology].append(
                    TopologyPrediction(
                        labels=labels,
                        scores=_scores_from_encoding(encoding).cpu(),
                    )
                )
    return predictions




# Compute AUROC and average precision for each topology across all test graphs.
def calculate_metrics(
    predictions: dict[str, list[TopologyPrediction]],
) -> dict[str, dict[str, float]]:
    """Average AUROC and average precision across graphs per topology."""
    metrics: dict[str, dict[str, float]] = {}
    for topology in TOPOLOGIES:
        cases = predictions.get(topology)
        if not cases:
            raise ValueError(f"No predictions were provided for {topology}")

        per_graph_auroc = []
        per_graph_average_precision = []
        for index, case in enumerate(cases):
            labels = case.labels.detach().cpu().numpy()
            scores = case.scores.detach().cpu().numpy()
            if labels.shape != scores.shape:
                raise ValueError(
                    f"Labels and scores have different shapes for "
                    f"{topology} graph {index}"
                )
            if len(set(labels.tolist())) != 2:
                raise ValueError(
                    f"AUROC requires normal and attacker agents in "
                    f"{topology} graph {index}"
                )
            per_graph_auroc.append(roc_auc_score(labels, scores))
            per_graph_average_precision.append(
                average_precision_score(labels, scores)
            )

        metrics[topology] = {
            "mean_auroc": float(sum(per_graph_auroc) / len(per_graph_auroc)),
            "mean_average_precision": float(
                sum(per_graph_average_precision)
                / len(per_graph_average_precision)
            ),
        }
    return metrics


def evaluate_checkpoint(
    experiment: str,
    checkpoint_path: Path,
    limit: int = 0,
    device: str = "cpu",
    embedding_batch_size: int = 32,
) -> dict[str, object]:
    """Run local test evaluation and return metrics with run metadata."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(device),
        weights_only=True,
    )
    model = _model_from_checkpoint(
        checkpoint, experiment, torch.device(device)
    )
    test_graphs = prepare_test_graphs(
        experiment=experiment,
        limit=limit,
        device=device,
        model_name=checkpoint["embedding_model"],
        embedding_batch_size=embedding_batch_size,
    )
    predictions = score_test_graphs(model, test_graphs, device=device)
    return {
        "experiment": experiment,
        "checkpoint": str(checkpoint_path),
        "test_graphs": len(test_graphs),
        "checkpoint_training_config": checkpoint["training_config"],
        "metrics": calculate_metrics(predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENT_FILES, default="MA-CSQA")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Defaults to artifacts/<experiment>_seed3701.pt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of local test graphs; 0 evaluates the full split",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to artifacts/<experiment>_evaluation.json",
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    if args.embedding_batch_size < 1:
        parser.error("--embedding-batch-size must be positive")

    checkpoint_path = args.checkpoint or (
        ARTIFACT_DIR / f"{args.experiment}_seed3701.pt"
    )
    result = evaluate_checkpoint(
        experiment=args.experiment,
        checkpoint_path=checkpoint_path,
        limit=args.limit,
        device=args.device,
        embedding_batch_size=args.embedding_batch_size,
    )

    output_path = args.output or (
        ARTIFACT_DIR / f"{args.experiment}_evaluation.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved evaluation to {output_path}")


if __name__ == "__main__":
    main()
