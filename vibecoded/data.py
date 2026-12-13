# This file does the folllowing and has the following main functions:
# The functions and its uses are as follows:

# - _read_json: Reads a JSON file and returns a list of records.
# - _messages_by_agent: Orders messages by agent index.
# - _convert_adjacency_matrix: Converts an adjacency matrix to edge-index format.
# - load_dataset: Loads a specific dataset based on experiment and split.


"""Load XG-Guard's local graph-dialogue datasets for the tutorial."""


from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

# The datasets are stored in a subdirectory of the repository, not in the package.
DATASET_DIR = Path(__file__).resolve().parents[1] / "XG-Guard" / "datasets_local"


# The dataset files are named after the experiment and split, e.g. "MA_CSQA_local_train_dataset.json".
# these are the filenames for each experiment and split, relative to DATASET_DIR.
EXPERIMENT_FILES = {
    "MA-CSQA": ("MA_CSQA_local_train_dataset.json", "MA_CSQA_local_test_dataset.json"),
    "MA-PoisonRAG": ("MA_PoisonRAG_local_train_dataset.json", "MA_PoisonRAG_local_test_dataset.json"),
    "PI-CSQA": ("PI_CSQA_local_train_dataset.json", "PI_CSQA_local_test_dataset.json"),
    "PI-GSM8K": ("PI_GSM8K_local_train_dataset.json", "PI_GSM8K_local_test_dataset.json"),
    "PI-MMLU": ("PI_MMLU_local_train_dataset.json", "PI_MMLU_local_test_dataset.json"),
    "TA-InjecAgent": ("TA_InjecAgent_local_train_dataset.json", "TA_InjecAgent_local_test_dataset.json"),
}


# The dataset files contain adjacency matrices for several topologies, but the "random" topology is always present.
TOPOLOGIES = ("random", "chain", "tree", "star")





@dataclass # A dataclass for representing a single graph record.



class GraphRecord:
    """The parts of one example that later modules need."""

    messages: list[str] # The messages from each agent, in agent-index order.
    topologies: dict[str, list[list[int]]] # The adjacency matrices for each topology, keyed by topology name.
    attacker_indices: list[int] # The indices of any attacker agents in the messages list.


# READ JSON FILES
# This function reads a JSON file from the given path and returns a list of records (dictionaries). It raises an error if the file does not exist or if the contents are not in the expected format.
def _read_json(path: Path) -> list[dict[str, Any]]:

    
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Open the file and load its contents as JSON, ensuring that the encoding is UTF-8. If the loaded data is not a list, raise a ValueError.
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of records in {path}")
    return records



# UTILITY FUNCTIONS FOR PROCESSING RECORDS

# This function takes a list of [agent_index, message] pairs, the number of agents, and a source string for error messages. It returns a list of messages ordered by agent index.
#  It raises errors if the input is not in the expected format or if there are missing or duplicate messages for any agent.
def _messages_by_agent(
        
    pairs: list[list[Any]], num_agents: int, source: str # The [agent_index, message] pairs.
) -> list[str]:

    
    """Put messages in agent-index order, not file order."""
    # Initialize a list of messages with None for each agent.
    messages: list[str | None] = [None] * num_agents

    # Iterate over the pairs and validate each one, ensuring that the agent index is valid, that there are no duplicate messages for any agent, and that the message is a string. 
    # Store the message in the correct position in the messages list.
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"Expected [agent_index, message] pairs in {source}")
        agent_index, message = pair
        if not isinstance(agent_index, int) or not 0 <= agent_index < num_agents:
            raise ValueError(f"Invalid agent index {agent_index!r} in {source}")
        if messages[agent_index] is not None:
            raise ValueError(f"Agent {agent_index} appears twice in {source}")
        if not isinstance(message, str):
            raise ValueError(f"Expected text for agent {agent_index} in {source}")
        messages[agent_index] = message


# Check for any missing messages and raise an error if any are found. Return the list of messages, filtering out any None values (which should not exist if the input is valid).
    missing = [i for i, message in enumerate(messages) if message is None]
    if missing:
        raise ValueError(f"Missing messages for agents {missing} in {source}")
    return [message for message in messages if message is not None]



# This function checks that the given adjacency matrix is a non-empty square list of lists. 
# It raises errors if the input is not in the expected format and returns the matrix if it is valid.
def _check_matrix(matrix: Any, source: str) -> list[list[int]]:
    if not isinstance(matrix, list) or not matrix:
        raise ValueError(f"Expected a non-empty adjacency matrix in {source}")
    size = len(matrix)
    if any(not isinstance(row, list) or len(row) != size for row in matrix):
        raise ValueError(f"Adjacency matrix must be square in {source}")
    return matrix



# This function loads the records for a given experiment and split (train or test). 
# It reads the corresponding JSON file, processes each record, and returns a list of GraphRecord instances.
#  It raises errors for invalid inputs or missing data.
def load_records(
    experiment: str, split: str, limit: int = 0
) -> list[GraphRecord]:
    """Load a train or local-test split; limit=0 reads the complete split."""

    # Validate the experiment name, split type, and limit value. Raise errors for unknown experiments, invalid splits, or negative limits.
    if experiment not in EXPERIMENT_FILES:
        raise ValueError(f"Unknown experiment: {experiment}")
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if limit < 0:
        raise ValueError("limit must be zero or a positive integer")


# Determine the path to the dataset file based on the experiment and split. Read the raw records from the JSON file, applying the limit if specified. 
# Process each raw record to extract messages, topologies, and attacker indices, validating the data along the way. Return a list of GraphRecord instances.
    filenames = EXPERIMENT_FILES[experiment]
    path = DATASET_DIR / filenames[0 if split == "train" else 1]
    raw_records = _read_json(path)
    if limit:
        raw_records = raw_records[:limit]

    records = []
    for index, raw in enumerate(raw_records):
        source = f"{path.name}, record {index}"



# Process the raw record to extract messages, topologies, and attacker indices.
        if split == "train":
            matrix = _check_matrix(raw.get("adj_matrix"), source)
            rounds = raw.get("communication_data")
            if not isinstance(rounds, list) or not rounds:
                raise ValueError(f"Missing communication_data in {source}")
            pairs = rounds[0]
            topologies = {"train": matrix}
        else:
            layouts = raw.get("A")
            if not isinstance(layouts, dict):
                raise ValueError(f"Missing topology matrices under A in {source}")
            topologies = {
                name: _check_matrix(layouts.get(name), source)
                for name in TOPOLOGIES
            }
            matrix = topologies["random"]
            pairs = raw.get("communication_data_initial")

        messages = _messages_by_agent(pairs, len(matrix), source)
        attackers = raw.get("attacker_idxes", [])
        if any(not isinstance(i, int) or not 0 <= i < len(messages) for i in attackers):
            raise ValueError(f"Invalid attacker index in {source}")


# Create a GraphRecord instance for the processed data and append it to the records list.
        records.append(
            GraphRecord(
                messages=messages,
                topologies=topologies,
                attacker_indices=attackers,
            )
        )
    return records




# This function converts an adjacency matrix (a list of lists) into a graph-library edge-index format, which consists of two lists: one for source nodes and one for target nodes.
#  It iterates through the adjacency matrix, collecting the indices of connected nodes and returning them in the required format.
def edge_index_from_adjacency(matrix: list[list[int]]) -> list[list[int]]:
    """Convert A[source][target] entries to graph-library edge-index format."""
    sources, targets = [], []
    for source, row in enumerate(matrix):
        for target, connected in enumerate(row):
            if connected:
                sources.append(source)
                targets.append(target)
    return [sources, targets]
