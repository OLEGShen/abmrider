import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any

class CrowdAnalyzer:
    def __init__(self, n_states: int):
        self.n_states = n_states

    def analyze_transitions(self, state_sequences: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute transition count matrix and Markov transition matrix.
        
        Args:
            state_sequences: List of lists, where each inner list is the state sequence for an agent.
            
        Returns:
            P: Normalized transition matrix (n_states x n_states)
            C: Count matrix (n_states x n_states)
        """
        C = np.zeros((self.n_states, self.n_states), dtype=int)
        
        for seq in state_sequences:
            for i in range(len(seq) - 1):
                u = seq[i]
                v = seq[i+1]
                if 0 <= u < self.n_states and 0 <= v < self.n_states:
                    C[u, v] += 1
                    
        # Normalize rows to get P
        # Handle division by zero for states that never transition out
        row_sums = C.sum(axis=1, keepdims=True)
        P = np.zeros_like(C, dtype=float)
        np.divide(C, row_sums, out=P, where=row_sums!=0)
        
        return P, C

    def compute_state_distributions(self, 
                                    state_sequences: List[List[int]], 
                                    time_sequences: List[List[int]]) -> pd.DataFrame:
        """
        Compute crowd state distribution at each time step.
        """
        # Flatten to (time, state) pairs
        data = []
        for states, times in zip(state_sequences, time_sequences):
            for s, t in zip(states, times):
                data.append({'time': t, 'state': s})
        
        df = pd.DataFrame(data)
        if df.empty:
            return pd.DataFrame()

        # Group by time and count states
        # Pivot: index=time, columns=state, values=count
        dist = df.groupby(['time', 'state']).size().unstack(fill_value=0)
        
        # Ensure all states are present columns
        for k in range(self.n_states):
            if k not in dist.columns:
                dist[k] = 0
        
        dist = dist.sort_index(axis=1) # Sort columns (states)
        
        # Normalize to get distribution (probability)
        dist_prob = dist.div(dist.sum(axis=1), axis=0)
        
        return dist_prob

    def analyze_behavior_correlation(self, 
                                     states: List[int], 
                                     behaviors: List[float], 
                                     behavior_name: str = 'metric') -> pd.DataFrame:
        """
        Compute E[b_{t+1} | s_t = k].
        Inputs must be aligned: states[i] corresponds to state at t, behaviors[i] at t+1.
        
        Args:
            states: List of states s_t.
            behaviors: List of behavior metrics b_{t+1}.
            
        Returns:
            DataFrame with mean, std, count for each state.
        """
        df = pd.DataFrame({'state': states, behavior_name: behaviors})
        
        stats = df.groupby('state')[behavior_name].agg(['mean', 'std', 'count'])
        
        # Reindex to ensure all states are shown (even if count 0)
        stats = stats.reindex(range(self.n_states), fill_value=0)
        
        return stats

    def save_results(self, 
                     transition_matrix: np.ndarray, 
                     distributions: pd.DataFrame, 
                     behavior_stats: pd.DataFrame,
                     output_dir: str):
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        np.save(os.path.join(output_dir, 'transition_matrix.npy'), transition_matrix)
        distributions.to_csv(os.path.join(output_dir, 'state_distributions.csv'))
        behavior_stats.to_csv(os.path.join(output_dir, 'behavior_stats.csv'))
