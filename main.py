import numpy as np
import pandas as pd
import random
import json
from tqdm import tqdm
from environment import Environment
from agent import AgentManager
from utils import load_model

def calculate_metrics(simulated_data, real_mean=4.02):
    """
    simulated_data: list of all daily working hours for all riders
    """
    sim_array = np.array(simulated_data)
    sim_mean = np.mean(sim_array)
    
    # Since we don't have the granular real data, we can only compute 
    # MAE/RMSE against the scalar Mean (which is a bit weird but best we can do)
    # OR we assume the user just wants to see the Sim Mean.
    
    mae = np.mean(np.abs(sim_array - real_mean))
    rmse = np.sqrt(np.mean((sim_array - real_mean)**2))
    
    return {
        "Real Mean": real_mean,
        "Simulated Mean": sim_mean,
        "MAE (vs Real Mean)": mae, # This is deviation from mean, effectively variance + bias
        "RMSE (vs Real Mean)": rmse
    }

def main():
    print("Initializing Simulation...")
    
    # Setup
    N_RIDERS = 100
    N_DAYS = 7
    MODE = 'deep_reasoning' # Options: 'deep_reasoning', 'history_trajectory'
    USE_MOCK_LLM = False
    
    tokenizer, model = load_model(mock=USE_MOCK_LLM)
    if model is None or tokenizer is None:
        raise RuntimeError("Model failed to load.")
    
    env = Environment(n_riders=N_RIDERS, base_demand_hours=405) # Target ~4.05 avg
    agents = AgentManager(n_riders=N_RIDERS, model=model, tokenizer=tokenizer, mode=MODE)
    
    all_hours = []
    daily_stats = []
    positions_rows = []
    agent_output_logs = []
    
    print(f"Starting simulation for {N_DAYS} days with {N_RIDERS} riders in mode '{MODE}'...")
    
    zone_centers = agents.zone_centers
    zone_list = agents.zone_list
    for i in range(N_RIDERS):
        agent = agents.riders[i]
        agent.strategy = 'normal'
        zone = zone_list[i % len(zone_list)]
        agent.zone = zone
        cx, cy = zone_centers.get(zone, (0.0, 0.0))
        agent.pos = (cx + random.uniform(-2.0, 2.0), cy + random.uniform(-2.0, 2.0))
        agent.last_income = 5.0 
        agent.last_total_hours = 5.0
    
    # Run Simulation
    for day in tqdm(range(N_DAYS)):
        # 1. Agents Decide
        strategies, decision_logs = agents.decide_strategies()
        
        # 2. Environment Step
        results, daily_demand = env.step(strategies)
        
        # 3. Agents Update State
        agents.update_state(results)
        
        # 4. Logging
        day_income = [r['income'] for r in results.values()]
        day_total_hours = [r['total_hours'] for r in results.values()]
        day_wait = [r['wait_hours'] for r in results.values()]
        
        strat_counts = [r['strategy'] for r in results.values()]
        
        daily_stats.append({
            'day': day + 1,
            'avg_income': np.mean(day_income),
            'avg_total_hours': np.mean(day_total_hours),
            'avg_wait_hours': np.mean(day_wait),
            'aggressive_pct': strat_counts.count('aggressive') / N_RIDERS
        })
        
        for rid, res in results.items():
            agent = agents.riders[rid]
            pos = agent.pos
            positions_rows.append({
                'day': day + 1,
                'rider_id': rid,
                'x': pos[0],
                'y': pos[1],
                'zone': res.get('zone', agent.zone),
                'income': res.get('income', 0.0),
                'total_hours': res.get('total_hours', 0.0)
            })
            
            # Log agent output source
            if rid in decision_logs:
                log_entry = decision_logs[rid]
                # Map source to requested format
                mode_map = {
                    'memory_driven': 'Intuition',
                    'reasoning_driven': 'Reasoning'
                }
                
                agent_output_logs.append({
                    'agent_id': rid,
                    'time_step': day + 1,
                    'decision_mode': mode_map.get(log_entry['source'], 'Intuition'),
                    'reasoning_text': log_entry.get('reasoning_text', ''),
                    'action_type': 'deliver_in_zone',
                    'target_zone': log_entry['zone'],
                    'strategy': log_entry['strategy'],
                    'distance': log_entry.get('distance', 0.0),
                    'path_id': f"{log_entry['zone']}_{log_entry['strategy']}",
                    'income': res.get('income', 0.0),
                    'total_hours': res.get('total_hours', 0.0)
                })
        
        all_hours.extend(day_total_hours)
        
        # Real-time progress visualization
        print(f"Day {day+1}/{N_DAYS} Completed. Avg Income: {np.mean(day_income):.2f}, Avg Hours: {np.mean(day_total_hours):.2f}")

    # Analysis
    print("\nSimulation Results:")
    print("-" * 30)
    print(f"Mode: {MODE}")
    
    last_day = daily_stats[-1]
    print(f"Final Day Avg Income: {last_day['avg_income']:.2f}")
    print(f"Final Day Avg Total Hours: {last_day['avg_total_hours']:.2f}")
    print(f"Final Day Avg Wait Hours: {last_day['avg_wait_hours']:.2f}")
    print(f"Final Day Aggressive Pct: {last_day['aggressive_pct']:.2f}")
    
    # Save Log
    import pandas as pd
    df = pd.DataFrame(daily_stats)
    df.to_csv('simulation_emergence_log.csv', index=False)
    pos_df = pd.DataFrame(positions_rows)
    pos_df.to_csv('simulation_positions_log.csv', index=False)
    with open('simulation_agent_outputs.json', 'w') as f:
        json.dump(agent_output_logs, f, ensure_ascii=False, indent=2)
    
    print("\nEmergence Process (First 5 vs Last 5 days):")
    print(pd.concat([df.head(), df.tail()]))

if __name__ == "__main__":
    main()
