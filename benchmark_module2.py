import argparse
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from intent_analysis import SpectralEmbedder


def build_synthetic_inputs(n_agents: int, n_steps: int, intuition_ratio: float) -> Dict[int, List[Tuple[int, str, str]]]:
    templates = [
        "Traffic is heavy on Main St, so I will take a detour.",
        "I have a high priority package, need to deliver fast.",
        "Battery is low, looking for charging station.",
        "Customer is not available, waiting for 5 minutes.",
        "Roadwork ahead, rerouting to avoid delays.",
        "I will consolidate nearby deliveries to reduce travel distance.",
    ]
    rng = np.random.default_rng(42)
    seqs: Dict[int, List[Tuple[int, str, str]]] = {}
    for aid in range(n_agents):
        steps = []
        for t in range(n_steps):
            mode = "Intuition" if rng.random() < intuition_ratio else "Reasoning"
            if mode == "Intuition":
                text = "EXPERIENCE_INTENT"
            else:
                text = templates[int(rng.integers(0, len(templates)))]
            steps.append((t, text, mode))
        seqs[aid] = steps
    return seqs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/syf/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--agents", type=int, default=100)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--k_eig", type=int, default=16)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--intuition_ratio", type=float, default=0.4)
    parser.add_argument("--amp_dtype", type=str, default="float16")
    args = parser.parse_args()

    embedder = SpectralEmbedder(
        model_name=args.model_path,
        gamma=args.gamma,
        k_eig=args.k_eig,
        device=args.device,
        local_files_only=True,
        max_length=args.max_length,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
        use_fixed_intuition=True,
        intuition_scale=1.0,
        enable_text_cache=True,
        text_cache_path=None,
    )

    seqs = build_synthetic_inputs(args.agents, args.steps, args.intuition_ratio)
    agent_grams = {}

    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    total = 0
    for t in range(args.steps):
        agent_ids = []
        texts = []
        modes = []
        for aid in range(args.agents):
            _, text, mode = seqs[aid][t]
            agent_ids.append(aid)
            texts.append(text)
            modes.append(mode)
        _emb, agent_grams = embedder.embed_batch(agent_ids, None, texts, modes, agent_grams)
        total += len(agent_ids)

    if embedder.enable_text_cache and embedder.text_cache_path:
        embedder.save_text_cache(embedder.text_cache_path)

    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    seconds = t1 - t0
    print(f"Processed {total} steps in {seconds:.3f}s")
    print(f"Throughput: {total / seconds:.1f} steps/s")
    print(f"Cache entries: {len(embedder.text_cache)}")


if __name__ == "__main__":
    main()

