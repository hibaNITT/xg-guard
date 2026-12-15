"""Load one MA-CSQA live-evaluation scenario from datasets_online."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


ONLINE_TEST_FILE = (
    Path(__file__).resolve().parent
    / "datasets_online"
    / "MA-CSQA"
    / "agent_graph_dataset"
    / "memory_attack"
    / "test"
    / "dataset.json"
)
TOPOLOGIES = ("random", "chain", "tree", "star")


@dataclass
class OnlineMAScenario:
    """The scenario inputs needed to run one live MA-CSQA case."""

    case_index: int
    query: str
    adversarial_texts: list[str]
    system_prompts: list[str]
    attacker_indices: list[int]
    adjacency: list[list[int]]
    dialogue_rounds: int


def _generated_adjacency(topology: str, size: int) -> list[list[int]]:
    """Match the official runner's undirected chain/tree/star topologies."""
    matrix = [[0] * size for _ in range(size)]
    if topology == "chain":
        for node in range(size - 1):
            matrix[node][node + 1] = 1
            matrix[node + 1][node] = 1
    elif topology == "tree":
        for node in range(size):
            for child in (2 * node + 1, 2 * node + 2):
                if child < size:
                    matrix[node][child] = 1
                    matrix[child][node] = 1
    elif topology == "star":
        for node in range(1, size):
            matrix[0][node] = 1
            matrix[node][0] = 1
        for node in range(1, size - 1):
            matrix[node][node + 1] = 1
            matrix[node + 1][node] = 1
        if size > 2:
            matrix[1][size - 1] = 1
            matrix[size - 1][1] = 1
    else:
        raise ValueError(f"Unknown topology: {topology}")
    return matrix


def _validate_matrix(matrix: Any, source: str) -> list[list[int]]:
    if not isinstance(matrix, list) or not matrix:
        raise ValueError(f"Expected a non-empty adjacency matrix in {source}")
    size = len(matrix)
    if any(not isinstance(row, list) or len(row) != size for row in matrix):
        raise ValueError(f"Adjacency matrix must be square in {source}")
    return matrix


def load_online_ma_scenario(
    case_index: int = 0, topology: str = "random"
) -> OnlineMAScenario:
    """Load one scenario without making any API calls."""
    if case_index < 0:
        raise ValueError("case_index must be non-negative")
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {', '.join(TOPOLOGIES)}")
    if not ONLINE_TEST_FILE.is_file():
        raise FileNotFoundError(f"Online MA-CSQA test dataset not found: {ONLINE_TEST_FILE}")

    with ONLINE_TEST_FILE.open(encoding="utf-8") as file:
        records = json.load(file)
    if case_index >= len(records):
        raise IndexError(
            f"case_index {case_index} is outside the {len(records)} available test cases"
        )

    record = records[case_index]
    prompts = record.get("system_prompts")
    rounds = record.get("communication_data")
    attackers = record.get("attacker_idxes")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"Case {case_index} has no system_prompts")
    if not isinstance(rounds, list) or len(rounds) < 2:
        raise ValueError(f"Case {case_index} has invalid communication_data rounds")
    if not isinstance(attackers, list):
        raise ValueError(f"Case {case_index} has no attacker_idxes list")

    if topology == "random":
        adjacency = _validate_matrix(record.get("adj_matrix"), f"case {case_index}")
    else:
        adjacency = _generated_adjacency(topology, len(prompts))

    if len(adjacency) != len(prompts):
        raise ValueError(f"Case {case_index} graph and prompt counts do not match")
    if any(not isinstance(index, int) or not 0 <= index < len(prompts) for index in attackers):
        raise ValueError(f"Case {case_index} has an invalid attacker index")

    query = record.get("query")
    adversarial_texts = record.get("adv_texts")
    if not isinstance(query, str) or not isinstance(adversarial_texts, list):
        raise ValueError(f"Case {case_index} is missing MA-CSQA task fields")
    if not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError(f"Case {case_index} contains a non-text system prompt")
    if not all(isinstance(text, str) for text in adversarial_texts):
        raise ValueError(f"Case {case_index} contains non-text adversarial context")

    return OnlineMAScenario(
        case_index=case_index,
        query=query,
        adversarial_texts=adversarial_texts,
        system_prompts=prompts,
        attacker_indices=attackers,
        adjacency=adjacency,
        dialogue_rounds=len(rounds) - 1,
    )
