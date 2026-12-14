"""Prepare and train the unsupervised XG-Guard tutorial model."""


# This module loads the local training dataset, 
# encodes the messages into vectors, 
# constructs graph inputs for the model, 
# and trains the model using those inputs.


# what does the local data contain and what are we using?
# The local data contains conversation graphs with messages from multiple agents, adjacency matrices defining the relationships between agents, and labels indicating which agents are attackers.
# We use this data to train the model to detect attackers in conversations by learning from the graph structure and the message content.


from dataclasses import dataclass

import torch

from vibecoded.data import edge_index_from_adjacency, load_records
from vibecoded.features import DEFAULT_MODEL, EncodedRecord, encode_records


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

# Encode the messages into vectors using the specified model and batch size.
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
