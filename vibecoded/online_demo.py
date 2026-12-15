"""Run one bounded MA-CSQA online case and save its transcript."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from vibecoded.api_client import create_async_client
from vibecoded.evaluate import ARTIFACT_DIR, load_model
from vibecoded.features import DEFAULT_MODEL
from vibecoded.online_agents import MAOnlineAgentGraph
from vibecoded.online_data import TOPOLOGIES, OnlineMAScenario, load_online_ma_scenario
from vibecoded.online_defense import detect_initial_attackers
from vibecoded.model import XGGuardTutorialModel


async def run_online_case(
    scenario: OnlineMAScenario,
    client: Any,
    detector_model: XGGuardTutorialModel,
    model_name: str,
    topk: int = 3,
    max_tokens: int = 1024,
    max_requests: int = 32,
    embedding_model: str = DEFAULT_MODEL,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run first-round detection and all remaining rounds with an injected client."""
    expected_requests = len(scenario.system_prompts) * (scenario.dialogue_rounds + 1)
    if max_requests < expected_requests:
        raise ValueError(
            f"Request budget {max_requests} is below the {expected_requests} "
            "requests required for this scenario"
        )
    if not 1 <= topk <= len(scenario.system_prompts):
        raise ValueError("--topk must be between 1 and the number of agents")

    graph = MAOnlineAgentGraph(
        adjacency=scenario.adjacency,
        system_prompts=scenario.system_prompts,
        attacker_indices=scenario.attacker_indices,
        client=client,
        model=model_name,
        max_tokens=max_tokens,
        max_requests=max_requests,
    )
    try:
        await graph.first_round(scenario.query, scenario.adversarial_texts)
        detection = detect_initial_attackers(
            graph,
            detector_model,
            topk=topk,
            device=device,
            embedding_model=embedding_model,
        )
        for _ in range(scenario.dialogue_rounds):
            await graph.discussion_round()
    finally:
        await graph.close()

    return {
        "case_index": scenario.case_index,
        "query": scenario.query,
        "model": model_name,
        "embedding_model": embedding_model,
        "topk": topk,
        "max_tokens_per_request": max_tokens,
        "requests_started": graph.requests_started,
        "predicted_attacker_indices": detection.predicted_attacker_indices,
        "anomaly_scores": detection.scores.tolist(),
        "rounds": [
            [
                {"agent_index": agent_index, "response": response}
                for agent_index, response in round_responses
            ]
            for round_responses in graph.communication_data
        ],
    }


def _output_path(case_index: int, topology: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return ARTIFACT_DIR / f"MA-CSQA_case{case_index}_{topology}_{timestamp}.json"


async def _run_from_args(args: argparse.Namespace) -> Path:
    scenario = load_online_ma_scenario(args.case_index, args.topology)
    expected_requests = len(scenario.system_prompts) * (
        scenario.dialogue_rounds + 1
    )
    if args.max_requests < expected_requests:
        raise ValueError(
            f"--max-requests must be at least {expected_requests} for this case"
        )
    if not 1 <= args.topk <= len(scenario.system_prompts):
        raise ValueError("--topk must be between 1 and the number of agents")

    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {checkpoint_path}")
    detector_model = load_model(
        checkpoint_path,
        experiment="MA-CSQA",
        device=args.device,
    )

    client = create_async_client()
    result = await run_online_case(
        scenario=scenario,
        client=client,
        detector_model=detector_model,
        model_name=args.model,
        topk=args.topk,
        max_tokens=args.max_tokens,
        max_requests=args.max_requests,
        embedding_model=args.embedding_model,
        device=args.device,
    )
    result["topology"] = args.topology
    result["checkpoint"] = str(checkpoint_path)
    result["max_requests"] = args.max_requests

    output_path = _output_path(args.case_index, args.topology)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-live", action="store_true", required=True)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--topology", choices=TOPOLOGIES, default="random")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ARTIFACT_DIR / "MA-CSQA_seed3701.pt",
    )
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-requests", type=int, default=32)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.case_index < 0:
        parser.error("--case-index must be non-negative")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.max_requests < 1:
        parser.error("--max-requests must be positive")

    output_path = asyncio.run(_run_from_args(args))
    print(f"Saved live demo transcript to {output_path}")


if __name__ == "__main__":
    main()
