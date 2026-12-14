"""Convert each agent's message into sentence- and token-level vectors."""

#use of this file is to convert the messages in the dataset into vector representations using a pre-trained sentence transformer model. The main functions are:
# - encode_records: Encodes all messages in the dataset and returns a list of EncodedRecord instances.



# Step 2 walkthrough — features.py:

# EncodedRecord groups two outputs for one graph: sentence vectors (one per agent) and token vectors (one sequence per agent). This keeps each graph's features together.
# encode_records flattens the messages from all records so the encoder can batch them efficiently. For example, two graphs with 2 and 3 agents become 5 messages in one list.
# Sentence Transformers is called twice: once for a fixed-size vector summarizing each whole message, and once with output_value="token_embeddings" to keep per-token vectors. This matches the two levels the model later scores.
# start and stop slice the flattened results back into the original graphs. That is important: the GNN needs the right vector attached to the right agent and graph.
# torch.as_tensor(..., dtype=torch.float32) turns the returned arrays into tensors usable by the model. The vectors are CPU tensors here; a training loop can move them to the selected device later.

from dataclasses import dataclass


#from pytorch import torch
import torch
from sentence_transformers import SentenceTransformer

from vibecoded.data import GraphRecord


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"



# This dataclass represents the vectorized text features for a single conversation graph.
@dataclass
class EncodedRecord:
    """The model-ready text features for one conversation graph."""

    sentence_vectors: torch.Tensor # A fixed-size vector for each message.
    token_vectors: list[torch.Tensor] # A list of token-level vectors for each message.



# This function encodes all messages in the dataset and returns a list of EncodedRecord instances.
def encode_records(

    # The list of graph records to encode.
    records: list[GraphRecord],
    device: str = "cpu",
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> list[EncodedRecord]:

    
    """Encode all messages, then regroup their vectors by conversation."""

    # Check for empty dataset or invalid batch size.
    if not records:
        raise ValueError("Cannot encode an empty dataset")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    # Flatten first so the embedding model can process messages in batches.
    messages = [message for record in records for message in record.messages]
    encoder = SentenceTransformer(model_name, device=device)

    # One fixed-size vector summarizes each complete message.
    sentence_output = encoder.encode(
        messages,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # Keep each token's vector too; the model uses this finer-grained signal.
    token_output = encoder.encode(
        messages,
        batch_size=batch_size,
        output_value="token_embeddings",
        convert_to_tensor=False,
        show_progress_bar=True,
    )
    if len(sentence_output) != len(messages) or len(token_output) != len(messages):
        raise RuntimeError("The embedding model returned a different number of rows than inputs")

    # Rebuild the graph boundaries lost during flattening.
    encoded_records: list[EncodedRecord] = []
    start = 0
    for record in records:
        stop = start + len(record.messages)
        sentence_vectors = torch.as_tensor(
            sentence_output[start:stop], dtype=torch.float32
        )
        token_vectors = [
            torch.as_tensor(tokens, dtype=torch.float32)
            for tokens in token_output[start:stop]
        ]
        encoded_records.append(
            EncodedRecord(
                sentence_vectors=sentence_vectors,
                token_vectors=token_vectors,
            )
        )
        start = stop

    return encoded_records
