import sys
import os
import numpy as np
import pandas as pd
import torch
from intent_analysis import IntentTracker, SpectralEmbedder, CognitiveClusterer, CrowdAnalyzer

def main():
    print("Starting Pipeline Test...")

    # 1. Generate Synthetic Data
    print("\n[Step 1] Generating Synthetic Logs...")
    agents = [1, 2, 3]
    time_steps = 10
    logs = []
    
    # Simple templates
    reasoning_templates = [
        "Traffic is heavy on Main St, so I will take a detour.",
        "I have a high priority package, need to deliver fast.",
        "Battery is low, looking for charging station.",
        "Customer is not available, waiting for 5 minutes."
    ]
    
    for t in range(time_steps):
        for aid in agents:
            # Randomly choose mode
            mode = np.random.choice(['Intuition', 'Reasoning'], p=[0.4, 0.6])
            
            log = {
                'agent_id': aid,
                'time_step': t,
                'decision_mode': mode,
                'action_type': 'move',
                'speed': np.random.rand() * 10
            }
            
            if mode == 'Reasoning':
                log['reasoning_text'] = np.random.choice(reasoning_templates)
            
            logs.append(log)
            
    print(f"Generated {len(logs)} logs.")

    # 2. Intent Tracking
    print("\n[Step 2] Running Intent Tracker...")
    tracker = IntentTracker()
    tracker.process_logs(logs)
    sequences = tracker.get_all_sequences()
    print(f"Tracked sequences for {len(sequences)} agents.")
    
    # 3. Spectral Embedding
    print("\n[Step 3] Running Spectral Embedder...")
    # Use CPU for test
    # Use local model path provided by user
    model_path = '/home/syf/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2'
    embedder = SpectralEmbedder(model_name=model_path, 
                                gamma=0.8, k_eig=4, device='cpu', use_fixed_intuition=True)
    
    embeddings_list = []
    meta_info = [] # store (agent_id, time, behavior)
    
    # We need to process sequentially for each agent to update Gram matrix
    agent_gram_matrices = {} 
    
    # Iterate time steps to simulate stream or iterate agents
    # The requirement says "Input: Single intent text ... History Gram".
    # We can iterate agent by agent.
    
    for aid, seq in sequences.items():
        G_curr = None
        for entry in seq:
            # Find corresponding behavior (speed) from logs
            # In a real app, we'd have a better lookup.
            # Here we just re-scan logs (inefficient but fine for test)
            behavior_val = next(l['speed'] for l in logs if l['agent_id'] == aid and l['time_step'] == entry.time_step)
            
            E_t, G_curr, _ = embedder.process_agent_step(entry.intent_content, entry.mode, G_curr)
            
            embeddings_list.append(E_t)
            meta_info.append({
                'agent_id': aid,
                'time_step': entry.time_step,
                'behavior': behavior_val
            })
            
    embeddings_matrix = np.array(embeddings_list)
    print(f"Generated embeddings matrix shape: {embeddings_matrix.shape}")

    # 4. Clustering
    print("\n[Step 4] Running Cognitive Clusterer...")
    k_clu = 3
    clusterer = CognitiveClusterer(k_clu=k_clu)
    clusterer.fit(embeddings_matrix)
    labels = clusterer.predict(embeddings_matrix)
    print(f"Clustering complete. Labels shape: {labels.shape}")
    
    stats = clusterer.get_cluster_stats(embeddings_matrix, labels)
    print("Cluster Stats:", stats)

    # 5. Crowd Analysis
    print("\n[Step 5] Running Crowd Analysis...")
    analyzer = CrowdAnalyzer(n_states=k_clu)
    
    # Reconstruct state sequences and aligned behaviors
    # meta_info is aligned with labels
    
    # Group by agent
    agent_states = {aid: [] for aid in agents}
    agent_behaviors = {aid: [] for aid in agents} # behaviors at t+1
    agent_times = {aid: [] for aid in agents}
    
    # Populate aligned data
    # We need to map (agent, time) -> state
    # Create a lookup
    state_lookup = {}
    behavior_lookup = {}
    
    for idx, info in enumerate(meta_info):
        aid = info['agent_id']
        t = info['time_step']
        s = labels[idx]
        b = info['behavior']
        state_lookup[(aid, t)] = s
        behavior_lookup[(aid, t)] = b
        
    # Build sequences
    for aid in agents:
        # Sort by time
        agent_logs = [l for l in logs if l['agent_id'] == aid]
        agent_logs.sort(key=lambda x: x['time_step'])
        
        # We need state at t and behavior at t+1
        # So we iterate up to T-1
        
        # Just sequence of states first
        seq_states = []
        seq_times = []
        
        for t in range(time_steps):
            if (aid, t) in state_lookup:
                seq_states.append(state_lookup[(aid, t)])
                seq_times.append(t)
                
        agent_states[aid] = seq_states
        agent_times[aid] = seq_times
        
        # For behavior correlation: state at t, behavior at t+1
        aligned_s = []
        aligned_b = []
        for t in range(time_steps - 1):
            if (aid, t) in state_lookup and (aid, t+1) in behavior_lookup:
                aligned_s.append(state_lookup[(aid, t)])
                aligned_b.append(behavior_lookup[(aid, t+1)])
        
        agent_behaviors[aid] = (aligned_s, aligned_b)

    # Transition Matrix
    all_state_seqs = list(agent_states.values())
    P, C = analyzer.analyze_transitions(all_state_seqs)
    print("Transition Matrix P:\n", P)
    
    # Distributions
    all_time_seqs = list(agent_times.values())
    dist_df = analyzer.compute_state_distributions(all_state_seqs, all_time_seqs)
    print("\nState Distributions (first 5 rows):\n", dist_df.head())
    
    # Behavior Correlation
    # Flatten all aligned pairs
    all_s_flat = []
    all_b_flat = []
    for aid in agents:
        s_list, b_list = agent_behaviors[aid]
        all_s_flat.extend(s_list)
        all_b_flat.extend(b_list)
        
    corr_df = analyzer.analyze_behavior_correlation(all_s_flat, all_b_flat, behavior_name='speed')
    print("\nBehavior Correlation (Speed):\n", corr_df)
    
    print("\nPipeline Test Completed Successfully.")

if __name__ == "__main__":
    main()
