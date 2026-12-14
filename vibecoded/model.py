"""Build sentence- and token-level graph contexts for each conversation."""

# in this file we define the model architecture that processes the encoded features of the conversation graphs.
#  The model uses two Graph Convolutional Networks (GCNs) to enrich the sentence and token embeddings with graph context. 



from dataclasses import dataclass # Define a dataclass to hold the model's outputs.

import torch
from torch import nn

# The model uses the GCNConv layer from PyTorch Geometric to perform graph convolutions on the sentence and token embeddings. 
# The GCNConv layer takes in node features and an edge index that defines the graph structure, and it outputs updated node features that incorporate information from neighboring nodes.

from torch_geometric.nn import GCNConv



# The `GraphEncoding` dataclass holds the outputs of the model for a single conversation, including enriched sentence and token features, as well as graph-wide context vectors.
@dataclass
class GraphEncoding:
    """Features and graph-wide contexts produced for one conversation."""

# tensor - a multidimensional array of numbers
# we use tensor shapes to represent the features of the conversation graph. 
# The sentence_nodes tensor has shape [agents, features], where each row corresponds to an agent's message embedding. 
# The enriched_tokens list contains tensors of shape [tokens, features] for each agent, representing the token-level embeddings.
#  The sentence_context and token_context tensors are mean-pooled representations of the entire conversation graph, capturing the overall context from both sentence and token perspectives.
    sentence_nodes: torch.Tensor 
    enriched_tokens: list[torch.Tensor]
    sentence_context: torch.Tensor
    token_context: torch.Tensor



# The `XGGuardTutorialModel` class defines the architecture of the model,
#  which consists of two GCN paths: one for sentence embeddings and one for token embeddings.
class XGGuardTutorialModel(nn.Module):
    """Two GCN paths that add communication context to text embeddings."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.sentence_gcn = GCNConv(feature_dim, feature_dim)
        self.token_gcn = GCNConv(feature_dim, feature_dim)


# The `encode_graph` method processes the sentence and token embeddings for a single conversation graph, applying the GCN layers to enrich the embeddings with graph context.
#howare we using 2 paths? 
# The model uses two separate GCN paths to process the sentence and token embeddings independently.
#  The sentence GCN path enriches the sentence embeddings with graph context,
#  while the token GCN path enriches the token embeddings. This allows the model to capture both high-level semantic information from the sentences and fine-grained information from the tokens, providing a comprehensive understanding of the conversation graph.
    def encode_graph(
        self,
        sentence_vectors: torch.Tensor, # [agents, features]
        token_vectors: list[torch.Tensor], # [agents, tokens, features]
        edge_index: torch.Tensor,
    ) -> GraphEncoding:

        
        """Return node features and mean contexts for a single graph."""
        if sentence_vectors.ndim != 2:
            raise ValueError("sentence_vectors must have shape [agents, features]")
        num_agents, feature_dim = sentence_vectors.shape
        if len(token_vectors) != num_agents:
            raise ValueError("There must be one token sequence per agent")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, edges]")
        if edge_index.dtype != torch.long:
            raise TypeError("edge_index must contain integer node indices")

        for agent_index, tokens in enumerate(token_vectors):
            if tokens.ndim != 2 or tokens.shape[1] != feature_dim:
                raise ValueError(
                    f"Token vectors for agent {agent_index} must have shape "
                    f"[tokens, {feature_dim}]"
                )
            if tokens.shape[0] == 0:
                raise ValueError(f"Agent {agent_index} has no token vectors")

        # Token sequences have different lengths, so average each one before
        # feeding one fixed-size feature vector per agent into the GCN.
        token_means = torch.stack([tokens.mean(dim=0) for tokens in token_vectors])

        # Each path keeps the original text embedding as a residual connection.
        sentence_nodes = (
            self.sentence_gcn(sentence_vectors, edge_index) + sentence_vectors
        )
        token_nodes = (
            self.token_gcn(sentence_vectors + token_means, edge_index)
            + sentence_vectors
        )

        # Add each agent's graph-aware token summary back to every token.
        enriched_tokens = [
            tokens + token_nodes[index].unsqueeze(0)
            for index, tokens in enumerate(token_vectors)
        ]

        sentence_context = sentence_nodes.mean(dim=0)
        token_context = torch.stack(
            [tokens.mean(dim=0) for tokens in enriched_tokens]
        ).mean(dim=0)



        return GraphEncoding(
            sentence_nodes=sentence_nodes,
            enriched_tokens=enriched_tokens,
            sentence_context=sentence_context,
            token_context=token_context,
        )
