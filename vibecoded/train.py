"""Prepare and train the unsupervised XG-Guard tutorial model."""

import argparse
from pathlib import Path
import random

# This module loads the local training dataset, 
# encodes the messages into vectors, 
# constructs graph inputs for the model, 
# and trains the model using those inputs.


# Training uses the messages and graph structure. Attacker indices are
# available in the source records, but this unsupervised loss never reads them.


from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.optim import Adam

from vibecoded.data import EXPERIMENT_FILES, edge_index_from_adjacency, load_records
from vibecoded.features import DEFAULT_MODEL, EncodedRecord, encode_records
from vibecoded.model import GraphEncoding, XGGuardTutorialModel


CHECKPOINT_DIR = Path(__file__).resolve().parent / "artifacts"


# how are using sentence and tokens here for the graph?
# The sentence vectors represent the overall meaning of each message,
# while the token vectors represent the individual words or subwords within each message.
# These are used to construct a graph where nodes are messages and edges represent relationships between them.

# how are we establishing the relationships between the messages?
# The relationships between messages are established using adjacency matrices that define the connections between agents in the conversation
# The adjacency matrices are converted to edge indices, which are used by the graph neural network to



@dataclass
class TrainingGraph:
    """Model inputs for one training conversation; no attacker labels."""

    sentence_vectors: torch.Tensor
    token_vectors: list[torch.Tensor]
    edge_index: torch.Tensor

# Prepare the training graphs by loading the data, encoding the messages, and constructing the graph inputs.
def prepare_training_graphs(
    experiment: str,
    limit: int = 0,
    device: str = "cpu",
    model_name: str = DEFAULT_MODEL,
    embedding_batch_size: int = 32,
) -> list[TrainingGraph]:
    
    """Load local training records and convert them into graph model inputs."""
    records = load_records(experiment, split="train", limit=limit)
    if not records:
        raise ValueError(f"No training records found for {experiment}")

    features: list[EncodedRecord] = encode_records(
        records,
        device=device,
        model_name=model_name,
        batch_size=embedding_batch_size,
    )


# Construct the training graphs by combining the sentence and token vectors with the edge indices derived from the adjacency matrices.
# whats happening in detail here? 
# For each record and its corresponding encoded features, we create a training graph by:
# 1. Extracting the adjacency matrix from the record's topologies.
# 2. Converting the adjacency matrix to an edge index tensor.
# 3. Creating a TrainingGraph instance with the sentence vectors, token vectors, and edge index.

# The resulting list of TrainingGraph instances is returned for use in model training.


    training_graphs = []
    for record, feature in zip(records, features, strict=True):
        adjacency = record.topologies["train"]
        edge_index = torch.tensor(
            edge_index_from_adjacency(adjacency),
            dtype=torch.long,
        )
        training_graphs.append(
            TrainingGraph(
                sentence_vectors=feature.sentence_vectors,
                token_vectors=feature.token_vectors,
                edge_index=edge_index,
            )
        )
    return training_graphs



# Compute the scores of each graph encoding against the given sentence and token contexts.
# why and how are we calculating the scores here?
# The scores are calculated to measure how well each agent's embeddings align with the overall context of the conversation graph. 
# This is done by taking the dot product of each agent's sentence and token embeddings


# how do we use those scores in the training loop?
# In the training loop, these scores are used to compute a contrastive loss that encourages the model 
# to produce embeddings that are more similar for agents within the same graph context and more dissimilar for agents across different graph contexts. 
# This helps the model learn to distinguish between normal and anomalous behavior in


def _scores_against_context(
    encoding: GraphEncoding,
    sentence_context: torch.Tensor,
    token_context: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one sentence and one token score for each agent."""
    sentence_scores = -(encoding.sentence_nodes @ sentence_context)
    token_scores = torch.stack(
        [-(tokens @ token_context).mean() for tokens in encoding.enriched_tokens]
    )
    return sentence_scores, token_scores




# how do we combine the sentence and token scores?
# We standardize both scores and then combine them by taking a weighted sum, where the weight is determined by the correlation between the two sets of scores.
def _fuse_scores(
    sentence_scores: torch.Tensor, token_scores: torch.Tensor
) -> torch.Tensor:
    """Standardize and combine the sentence- and token-level scores."""
    if sentence_scores.shape != token_scores.shape:
        raise ValueError("Sentence and token scores must have the same shape")
    if sentence_scores.numel() < 2:
        raise ValueError("Score fusion needs at least two agents")

    sentence_std = sentence_scores.std().clamp_min(1e-8)
    token_std = token_scores.std().clamp_min(1e-8)
    sentence_scores = (sentence_scores - sentence_scores.mean()) / sentence_std
    token_scores = (token_scores - token_scores.mean()) / token_std
    coupling = (sentence_scores * token_scores).mean()
    return sentence_scores + coupling * token_scores



# Compute the contrastive loss for a batch of graph encodings, encouraging matching graph contexts to score normal and shuffled ones as anomalous.
# how do we calculate the contrastive loss here?
# The contrastive loss is calculated by comparing the scores of each graph encoding against its own context and against the context of another graph in the batch. 
# The loss encourages the model to produce embeddings that are more similar for agents within the same graph context and more dissimilar for agents across different graph contexts. 
# This is done by computing the binary cross-entropy loss for both positive (matching) and negative (shuffled) pairs of graph encodings, and combining them with a weighting factor alpha
#  that controls the importance of the negative loss relative to the positive loss.


def contrastive_batch_loss(
    encodings: list[GraphEncoding], alpha: float = 1e-4
) -> torch.Tensor:
    """Teach matching graph contexts to score normal and shuffled ones anomalous."""
    if len(encodings) < 2:
        raise ValueError("A batch needs at least two graphs for shuffled negatives")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    sentence_contexts = torch.stack([item.sentence_context for item in encodings])
    token_contexts = torch.stack([item.token_context for item in encodings])

    # Rotate contexts so each graph is paired with another graph's context.
    negative_sentence_contexts = sentence_contexts.roll(shifts=1, dims=0)
    negative_token_contexts = token_contexts.roll(shifts=1, dims=0)

    positive_scores = [
        _scores_against_context(item, item.sentence_context, item.token_context)
        for item in encodings
    ]
    negative_scores = [
        _scores_against_context(
            item,
            negative_sentence_contexts[index],
            negative_token_contexts[index],
        )
        for index, item in enumerate(encodings)
    ]

    positive_logits = _fuse_scores(
        torch.stack([scores[0] for scores in positive_scores]),
        torch.stack([scores[1] for scores in positive_scores]),
    ).reshape(-1) / 2
    negative_logits = _fuse_scores(
        torch.stack([scores[0] for scores in negative_scores]),
        torch.stack([scores[1] for scores in negative_scores]),
    ).reshape(-1) / 2

    # These are context-match labels, not attacker labels from the dataset.
    positive_loss = F.binary_cross_entropy_with_logits(
        positive_logits, torch.zeros_like(positive_logits)
    )
    negative_loss = F.binary_cross_entropy_with_logits(
        negative_logits, torch.ones_like(negative_logits)
    )
    return positive_loss + alpha * negative_loss



# Create batches of graph indices for training.why?
# Batching is used to efficiently process multiple graphs in parallel during training, allowing the model to learn from a diverse set of examples in each iteration.

def _make_batches(
    num_graphs: int, batch_size: int, generator: torch.Generator
) -> list[list[int]]:
    if batch_size < 2:
        raise ValueError("batch_size must be at least two for shuffled negatives")
    if num_graphs < 2:
        raise ValueError("Training needs at least two graphs")

    indices = torch.randperm(num_graphs, generator=generator).tolist()
    batches = [
        indices[start : start + batch_size]
        for start in range(0, num_graphs, batch_size)
    ]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2].extend(batches.pop())
    return batches



# Train the model for one epoch.
# epoch - An epoch is a complete pass through the entire training dataset. 
# In this function, we shuffle the training graphs and process them in batches, updating the model's weights based on the computed loss for each batch.
def train_one_epoch(
    model: XGGuardTutorialModel,
    graphs: list[TrainingGraph],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    alpha: float,
    device: torch.device,
    generator: torch.Generator,
) -> float:
    """Run one shuffled pass over the prepared graphs and update model weights."""
    model.train()
    batches = _make_batches(len(graphs), batch_size, generator)
    total_loss = 0.0

    for graph_indices in batches:
        optimizer.zero_grad(set_to_none=True)
        encodings = []
        for index in graph_indices:
            graph = graphs[index]
            encodings.append(
                model.encode_graph(
                    graph.sentence_vectors.to(device),
                    [tokens.to(device) for tokens in graph.token_vectors],
                    graph.edge_index.to(device),
                )
            )

        loss = contrastive_batch_loss(encodings, alpha=alpha)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(batches)


# Train the model on the specified experiment and save the checkpoint.
def train_model(
    experiment: str = "MA-CSQA",
    limit: int = 16,
    epochs: int = 2,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    weight_decay: float = 2e-4,
    alpha: float = 1e-4,
    seed: int = 3701,
    device: str = "cpu",
    model_name: str = DEFAULT_MODEL,
    embedding_batch_size: int = 32,
) -> Path:
    """Train the model and save its weights and configuration."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")

    random.seed(seed)
    torch.manual_seed(seed)
    training_graphs = prepare_training_graphs(
        experiment=experiment,
        limit=limit,
        device=device,
        model_name=model_name,
        embedding_batch_size=embedding_batch_size,
    )
    if len(training_graphs) < 2:
        raise ValueError("Training needs at least two graphs for shuffled negatives")

    device_obj = torch.device(device)
    feature_dim = training_graphs[0].sentence_vectors.shape[1]
    model = XGGuardTutorialModel(feature_dim).to(device_obj)
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    batch_generator = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        mean_loss = train_one_epoch(
            model=model,
            graphs=training_graphs,
            optimizer=optimizer,
            batch_size=batch_size,
            alpha=alpha,
            device=device_obj,
            generator=batch_generator,
        )
        print(f"epoch {epoch + 1}/{epochs} - loss: {mean_loss:.4f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{experiment}_seed{seed}.pt"
    torch.save(
        {
            "experiment": experiment,
            "embedding_model": model_name,
            "feature_dim": feature_dim,
            "model_state_dict": model.state_dict(),
            "training_config": {
                "limit": limit,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "alpha": alpha,
                "seed": seed,
            },
        },
        checkpoint_path,
    )
    return checkpoint_path



# The main function parses command-line arguments, sets up the training configuration, and calls train_model to execute the training process.
#  It also handles validation of input parameters and prints the path to the saved checkpoint after training is complete.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENT_FILES, default="MA-CSQA")
    parser.add_argument("--limit", type=int, default=16, help="0 uses the full training split")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3701)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least two")

    checkpoint_path = train_model(
        experiment=args.experiment,
        limit=args.limit,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        alpha=args.alpha,
        seed=args.seed,
        device=args.device,
        embedding_batch_size=args.embedding_batch_size,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()