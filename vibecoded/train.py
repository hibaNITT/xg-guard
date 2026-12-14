"""Prepare and train the unsupervised XG-Guard tutorial model."""


# This module loads the local training dataset, 
# encodes the messages into vectors, 
# constructs graph inputs for the model, 
# and trains the model using those inputs.


# Training uses the messages and graph structure. Attacker indices are
# available in the source records, but this unsupervised loss never reads them.


from dataclasses import dataclass

import torch
from torch.nn import functional as F

from vibecoded.data import edge_index_from_adjacency, load_records
from vibecoded.features import DEFAULT_MODEL, EncodedRecord, encode_records
from vibecoded.model import GraphEncoding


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


# contrastive_batch_loss uses each graph's own contexts as positive pairs (target 0), then rotates the batch's contexts so each graph is compared with a different graph's contexts (target 1). alpha weights that second loss.