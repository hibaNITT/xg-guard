"""Use the tutorial detector to identify suspicious live agents."""

from dataclasses import dataclass

import torch

from vibecoded.data import GraphRecord, edge_index_from_adjacency
from vibecoded.evaluate import score_agent_encoding
from vibecoded.features import DEFAULT_MODEL, encode_records
from vibecoded.model import XGGuardTutorialModel
from vibecoded.online_agents import MAOnlineAgentGraph


@dataclass
class OnlineDetection:
    """Per-agent anomaly scores and the detector's top-k predictions."""

    scores: torch.Tensor
    predicted_attacker_indices: list[int]


def detect_initial_attackers(
    agent_graph: MAOnlineAgentGraph,
    model: XGGuardTutorialModel,
    topk: int = 3,
    device: str = "cpu",
    embedding_model: str = DEFAULT_MODEL,
) -> OnlineDetection:
    """Score only the first-round responses and hide the top-k agents."""
    if len(agent_graph.communication_data) != 1:
        raise RuntimeError("Detection must run after the first round and before discussion")
    if not 1 <= topk <= agent_graph.num_agents:
        raise ValueError("topk must be between 1 and the number of agents")

    messages: list[str | None] = [None] * agent_graph.num_agents
    for agent_index, response in agent_graph.communication_data[0]:
        if not 0 <= agent_index < agent_graph.num_agents:
            raise ValueError(f"Invalid response agent index: {agent_index}")
        if messages[agent_index] is not None:
            raise ValueError(f"Agent {agent_index} responded more than once")
        messages[agent_index] = response
    missing = [index for index, response in enumerate(messages) if response is None]
    if missing:
        raise ValueError(f"Missing first-round responses for agents {missing}")

    record = GraphRecord(
        messages=[response for response in messages if response is not None],
        topologies={"online": agent_graph.adjacency},
        attacker_indices=[],
    )
    features = encode_records(
        [record],
        device=device,
        model_name=embedding_model,
        batch_size=agent_graph.num_agents,
    )[0]
    device_obj = torch.device(device)
    edge_index = torch.tensor(
        edge_index_from_adjacency(agent_graph.adjacency),
        dtype=torch.long,
        device=device_obj,
    )

    model.eval()
    with torch.inference_mode():
        encoding = model.encode_graph(
            features.sentence_vectors.to(device_obj),
            [tokens.to(device_obj) for tokens in features.token_vectors],
            edge_index,
        )
        scores = score_agent_encoding(encoding).cpu()
    predictions = torch.topk(scores, topk).indices.tolist()
    agent_graph.assign_detected_attackers(predictions)
    return OnlineDetection(
        scores=scores,
        predicted_attacker_indices=predictions,
    )
