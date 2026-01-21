import random
import json
import re
from collections import deque
from utils import get_llm_response

class RiderAgent:
    def __init__(self, agent_id, zone_list, start_zone='Z1', initial_mode='memory_driven'):
        self.id = agent_id
        self.zone_list = zone_list
        self.zone = start_zone
        self.pos = (0.0, 0.0)
        self.history = [] # List of {day, zone, income, strategy}
        self.memory = deque(maxlen=7) # Rolling memory for "Memory Mode" logic
        self.last_income = 0.0
        self.last_total_hours = 0.0
        self.strategy = 'normal'
        self.shared_info = {} # {zone: {avg_income: float, count: int, efficiency: float}}
        self.mode = initial_mode # 'memory_driven' or 'reasoning_driven'

    def update_mode(self, global_avg_efficiency):
        """
        Dynamically switch mode based on performance.
        Efficiency = income / total_hours
        """
        if not self.history:
            return

        last = self.history[-1]
        my_eff = last['income'] / last['total_hours'] if last['total_hours'] > 0 else 0.0
        
        # If performing significantly worse than average (e.g., < 80%), switch mode to explore
        if my_eff < global_avg_efficiency * 0.8:
            # Toggle mode
            self.mode = 'reasoning_driven' if self.mode == 'memory_driven' else 'memory_driven'
        
        # Occasional random switch to prevent getting stuck (5% chance)
        if random.random() < 0.05:
             self.mode = 'reasoning_driven' if self.mode == 'memory_driven' else 'memory_driven'

    def perceive_and_share(self, neighbors, current_zone_orders):
        """
        Exchange info with neighbors (dist < threshold).
        Update shared_info.
        """
        # Reset shared info for the day
        self.shared_info = {}
        
        # Self-knowledge
        if self.history:
            last = self.history[-1]
            eff = last['income'] / last['total_hours'] if last['total_hours'] > 0 else 0
            self.shared_info[self.zone] = {
                'avg_income': last['income'],
                'count': 1,
                'efficiency': eff,
                'order_density': current_zone_orders.get(self.zone, 0)
            }

        # Ingest neighbor info
        for n in neighbors:
            nz = n.zone
            if n.history:
                n_last = n.history[-1]
                n_eff = n_last['income'] / n_last['total_hours'] if n_last['total_hours'] > 0 else 0
                
                if nz not in self.shared_info:
                    self.shared_info[nz] = {'avg_income': 0, 'count': 0, 'efficiency': 0, 'order_density': 0}
                
                # Simple averaging of perceived info
                curr = self.shared_info[nz]
                curr['avg_income'] += n_last['income']
                curr['efficiency'] += n_eff
                curr['order_density'] += current_zone_orders.get(nz, 0) # Assuming neighbor shares their perception
                curr['count'] += 1

        # Average out
        for z in self.shared_info:
            c = self.shared_info[z]['count']
            if c > 1:
                self.shared_info[z]['avg_income'] /= c
                self.shared_info[z]['efficiency'] /= c
                self.shared_info[z]['order_density'] /= c

    def decide_target_zone(self, mode, global_probs, zone_centers, top_zone_info=None):
        """
        Decide next zone based on mode.
        mode: 'memory_driven' or 'reasoning_driven' (LLM)
        top_zone_info: (zone_name, avg_income) of yesterday's best zone
        """
        scores = {}
        current_pos = self.pos

        # Herding Logic: If Memory Mode, strongly prefer Top Zone
        herding_boost = {}
        if mode == 'memory_driven' and top_zone_info:
            best_z, _ = top_zone_info
            herding_boost[best_z] = 5.0 # Strong attraction
            
        for z in self.zone_list:
            # 1. Base Score
            score = 0.0
            
            # Distance Cost (Inverse distance)
            zx, zy = zone_centers[z]
            dist = ((zx - current_pos[0])**2 + (zy - current_pos[1])**2)**0.5
            dist_factor = 1.0 / (1.0 + dist * 0.1) # Decays with distance

            if mode == 'memory_driven':
                # Use personal memory + shared info
                # Personal history in this zone
                personal_score = 0
                p_count = 0
                for m in self.memory:
                    if m['zone'] == z:
                        personal_score += m['income']
                        p_count += 1
                if p_count > 0:
                    personal_score /= p_count
                
                # Shared info
                shared_score = 0
                if z in self.shared_info:
                    shared_score = self.shared_info[z]['avg_income']
                
                # Weighting: 40% personal, 40% shared, 20% distance convenience
                # If no info, default to small random base
                base_val = personal_score * 0.4 + shared_score * 0.4
                if base_val == 0:
                    base_val = 10.0 # Exploration baseline
                
                score = base_val * (0.8 + 0.4 * dist_factor)
                
                # Apply Herding Boost
                if z in herding_boost:
                    score *= herding_boost[z]

            else: # reasoning_driven (LLM)
                # Use global LLM probability as base attractiveness
                llm_prob = global_probs.get(z, 0.0)
                # Modulate by distance (user requirement: consider distance)
                # If LLM says Z1 is hot (0.5), but I am far, maybe I still go, but less likely than if I was close.
                score = llm_prob * (0.5 + 1.5 * dist_factor)

            scores[z] = max(0.001, score)

        # Softmax selection to allow exploration
        total_score = sum(scores.values())
        r = random.random() * total_score
        acc = 0
        for z, s in scores.items():
            acc += s
            if r <= acc:
                return z
        return self.zone_list[0] # Fallback

class AgentManager:
    def __init__(self, n_riders=100, model=None, tokenizer=None, mode='deep_reasoning', zone_config=None):
        """
        mode: 'deep_reasoning' (LLM) or 'history_trajectory' (Memory)
        """
        self.n_riders = n_riders
        self.model = model
        self.tokenizer = tokenizer
        self.mode = mode # This sets the system-wide default mode, can be toggled
        self.zone_config = zone_config if zone_config else {f'Z{i}': {'demand_ratio': 0.1} for i in range(1, 11)}
        self.zone_list = list(self.zone_config.keys())
        self.zone_centers = self._build_zone_centers(self.zone_list)
        
        # Initialize RiderAgents
        self.riders = {}
        init_mode = 'reasoning_driven' if mode == 'deep_reasoning' else 'memory_driven'
        for i in range(n_riders):
            # Uniform start
            start_zone = self.zone_list[i % len(self.zone_list)]
            agent = RiderAgent(i, self.zone_list, start_zone, initial_mode=init_mode)
            # Set initial pos to zone center
            agent.pos = self.zone_centers[start_zone]
            self.riders[i] = agent

        self.share_radius = 4.0
        self.day = 0
        self.daily_income_mean = []
        self.daily_hours_mean = []
        
    def decide_strategies(self):
        strategies = {}
        logs = {}
        
        # 0. Update Agent Modes based on Income Ranking (The "20% Rule")
        # Logic: Only bottom 20% of riders (struggling) seek "Reasoning" (LLM help).
        # Top 80% rely on "Memory" (Experience).
        
        # Sort riders by last_income (ascending)
        sorted_riders = sorted(self.riders.values(), key=lambda x: x.last_income)
        cutoff_idx = int(self.n_riders * 0.2)
        
        # Bottom 20% -> Reasoning
        for agent in sorted_riders[:cutoff_idx]:
            agent.mode = 'reasoning_driven'
            
        # Top 80% -> Memory
        for agent in sorted_riders[cutoff_idx:]:
            agent.mode = 'memory_driven'

        # 1. Global Context (LLM) - Only if in reasoning mode or for hybrid context
        global_probs = {}
        strat_probs = {'aggressive': 0.33, 'normal': 0.33, 'relaxed': 0.33}
        llm_reasoning_text = ""
        
        # We always fetch LLM distribution to support reasoning_driven agents
        try:
            distribution = self._get_llm_distribution()
            global_probs = distribution['zone_probs']
            strat_probs = distribution['strategy_probs']
            llm_reasoning_text = distribution.get('reasoning', "")
        except Exception as e:
            print(f"LLM Error, using fallback: {e}")
            global_probs = {z: 1/len(self.zone_list) for z in self.zone_list}
        
        # 2. State Machine: Perceive -> Share -> Decide -> Act
        
        # Snapshot of current positions for neighbor calculation
        # Optimization: Don't do O(N^2). Use a simple grid or just loop if N=100 (10k checks is fine).
        agents_list = list(self.riders.values())
        
        # Mock current order density for sharing (in real sim, this comes from Env, but Agent estimates it)
        # We use the global config demand ratio as a proxy for "visible orders"
        current_zone_orders = {z: self.zone_config[z]['demand_ratio'] * 1000 for z in self.zone_list} 

        for agent in agents_list:
            # 2.1 Identify Neighbors
            neighbors = []
            for other in agents_list:
                if agent.id == other.id: continue
                if self._distance(agent.pos, other.pos) <= self.share_radius:
                    neighbors.append(other)
            
            # 2.2 Perceive & Share
            agent.perceive_and_share(neighbors, current_zone_orders)
            
            # 2.3 Decide Target Zone
            # Map system mode to agent mode logic
            # agent_mode = 'reasoning_driven' if self.mode == 'deep_reasoning' else 'memory_driven' 
            # NOW: Use agent's own dynamic mode
            agent_mode = agent.mode
            
            top_info = None
            if hasattr(self, 'top_zone_yesterday'):
                top_info = (self.top_zone_yesterday, self.top_zone_income)
                
            target_zone = agent.decide_target_zone(agent_mode, global_probs, self.zone_centers, top_zone_info=top_info)
            
            # 2.4 Decide Strategy (Aggressiveness)
            # In reasoning mode, use LLM distribution. In memory mode, stick to what worked or random.
            target_strat = 'normal'
            if agent_mode == 'reasoning_driven':
                target_strat = self._sample_choice(strat_probs)
            else:
                # Simple memory strategy: if last income high, keep strategy, else explore
                if agent.history and agent.history[-1]['income'] > 200: # Arbitrary threshold
                     target_strat = agent.history[-1]['strategy']
                else:
                     target_strat = random.choice(['aggressive', 'normal', 'relaxed'])

            # 2.5 Log Decision
            strategies[agent.id] = {'zone': target_zone, 'strategy': target_strat}
            
            # Reasoning Text Logic
            # If agent used reasoning, provide the LLM text. If memory, maybe provide short note.
            reasoning_out = ""
            if agent_mode == 'reasoning_driven':
                reasoning_out = llm_reasoning_text
            
            logs[agent.id] = {
                'source': agent_mode,
                'zone': target_zone,
                'strategy': target_strat,
                'neighbors_count': len(neighbors),
                'reasoning_text': reasoning_out,
                'distance': self._distance(agent.pos, self.zone_centers[target_zone])
            }
            
            # Update Agent State for next step (Movement happens here abstractly)
            agent.zone = target_zone
            agent.strategy = target_strat
            agent.pos = self._move_towards_zone(agent.pos, target_zone)

        return strategies, logs

    def _build_zone_centers(self, zones):
        centers = {}
        cols = 5
        spacing = 6.0
        for idx, z in enumerate(zones):
            row = idx // cols
            col = idx % cols
            centers[z] = (col * spacing, -row * spacing)
        return centers

    def _sample_choice(self, prob_dict):
        items = list(prob_dict.items())
        labels = [k for k, _ in items]
        weights = [max(0.0, float(v)) for _, v in items]
        total = sum(weights)
        if total <= 0:
            return random.choice(labels)
        r = random.random() * total
        acc = 0.0
        for label, w in zip(labels, weights):
            acc += w
            if r <= acc:
                return label
        return labels[-1]

    def _distance(self, a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _local_zone_income(self, rider_id):
        # Legacy method kept for compatibility if needed, but logic moved to RiderAgent
        pass

    def _move_towards_zone(self, pos, zone):
        cx, cy = self.zone_centers.get(zone, (0.0, 0.0))
        nx = pos[0] + 0.6 * (cx - pos[0]) + random.uniform(-0.5, 0.5)
        ny = pos[1] + 0.6 * (cy - pos[1]) + random.uniform(-0.5, 0.5)
        return (nx, ny)

    def _normalize_probs(self, prob_dict, keys):
        cleaned = {}
        for k in keys:
            try:
                v = float(prob_dict.get(k, 0))
            except Exception:
                v = 0.0
            cleaned[k] = max(0.0, v)
        total = sum(cleaned.values())
        if total <= 0:
            return None
        return {k: v / total for k, v in cleaned.items()}

    def _extract_json(self, text):
        text = text.strip()
        # Clean markdown
        text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^```\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'```$', '', text, flags=re.MULTILINE)
        
        # 1. Try finding outermost braces using a counter (robust to nested braces)
        # This is safer than regex for nested structures
        start_idx = text.find('{')
        if start_idx != -1:
            open_braces = 0
            end_idx = -1
            for i in range(start_idx, len(text)):
                if text[i] == '{':
                    open_braces += 1
                elif text[i] == '}':
                    open_braces -= 1
                    if open_braces == 0:
                        end_idx = i
                        break
            
            if end_idx != -1:
                potential_json = text[start_idx:end_idx+1]
                # Try to fix common trailing comma issue
                potential_json_fixed = re.sub(r',\s*}', '}', potential_json)
                try:
                    return json.loads(potential_json)
                except:
                    try:
                        return json.loads(potential_json_fixed)
                    except:
                        pass

        # 2. Fallback: Simple first '{' and last '}'
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            potential_json = text[start_idx:end_idx+1]
            try:
                return json.loads(potential_json)
            except:
                pass

        # 3. Try direct load (if clean)
        try:
            return json.loads(text)
        except:
            pass
            
        return None

    def _coerce_zone_probs(self, prob_dict):
        if not isinstance(prob_dict, dict):
            return None
        normalized = {}
        for k, v in prob_dict.items():
            key = str(k).strip()
            if key in self.zone_list:
                normalized[key] = v
                continue
            key_upper = key.upper()
            digits = re.findall(r'\d+', key_upper)
            if digits:
                z = f"Z{int(digits[0])}"
                if z in self.zone_list:
                    normalized[z] = v
        return self._normalize_probs(normalized, self.zone_list)

    def _get_llm_distribution(self):
        if not self.model or not self.tokenizer:
            print("WARNING: LLM not available, using fallback rule.")
            return self._get_rule_decision()
            
        zone_info = {z: self.zone_config[z]['demand_ratio'] for z in self.zone_list}
        summary_parts = []
        if hasattr(self, 'last_day_stats'):
            summary_parts.append(self.last_day_stats)
        if hasattr(self, 'last_day_overview'):
            summary_parts.append(self.last_day_overview)
        if hasattr(self, 'trend_summary'):
            summary_parts.append(self.trend_summary)
        summary_text = "\n".join([p for p in summary_parts if p]) or "No history"
        mode_text = "Mixed (Dynamic Switching)"
        
        # Enhanced Context for LLM
        prompt = f"""
You are the "Central Brain" for a fleet of delivery riders.
Goal: Optimize total fleet income.
Context:
- Riders switch between "Memory Mode" and "Reasoning Mode".
- Guide "Reasoning" riders to under-served zones.

Current State:
{summary_text}

Task:
Return a JSON object with `zone_probs`, `strategy_probs`, and `reasoning`.
STRICTLY JSON ONLY. NO MARKDOWN. NO EXPLANATIONS.
START YOUR RESPONSE DIRECTLY WITH "{{".
KEEP REASONING SHORT (<20 words).

Example Output:
{{
  "reasoning": "High demand in Z1 and Z2, shifting capacity to balance load.",
  "zone_probs": {{"Z1": 0.2, "Z2": 0.2, "Z3": 0.1, "Z4": 0.1, "Z5": 0.1, "Z6": 0.1, "Z7": 0.05, "Z8": 0.05, "Z9": 0.05, "Z10": 0.05}},
  "strategy_probs": {{"aggressive": 0.4, "normal": 0.4, "relaxed": 0.2}}
}}

Format:
{{
  "reasoning": "Observed high demand in Z1, shifting capacity...",
  "zone_probs": {{"Z1": 0.1, ...}},
  "strategy_probs": {{"aggressive": 0.5, ...}}
}}
"""
        response = get_llm_response(self.model, self.tokenizer, prompt)
        
        # Log raw response for debugging
        print(f"DEBUG: Raw LLM Response: {response[:200]}...") 
        
        for i in range(4):
            data = self._extract_json(response)
            if data:
                zone_probs = self._coerce_zone_probs(data.get('zone_probs', {}))
                strat_probs = self._normalize_probs(data.get('strategy_probs', {}), ['aggressive', 'normal', 'relaxed'])
                reasoning = data.get('reasoning', '')
                if zone_probs and strat_probs:
                    return {'zone_probs': zone_probs, 'strategy_probs': strat_probs, 'reasoning': reasoning}
            
            # If failing, try simpler repair prompt
            repair_prompt = f"""
STRICTLY return ONLY the JSON object. Do not include "Okay", "Here is", or any other text.
Format:
{{
  "reasoning": "I observe that...",
  "zone_probs": {{"Z1": 0.1, "Z2": 0.1, ...}},
  "strategy_probs": {{"aggressive": 0.5, "normal": 0.4, "relaxed": 0.1}}
}}
"""
            response = get_llm_response(self.model, self.tokenizer, repair_prompt)
        
        print("WARNING: LLM failed to return valid distribution after retries. Using fallback.")
        print(f"Last failed response: {response[:200]}...") # Log partial response
        return self._get_rule_decision()

    def _get_rule_decision(self):
        zone_probs = {z: 1/len(self.zone_list) for z in self.zone_list}
        return {
            'zone_probs': zone_probs,
            'strategy_probs': {'aggressive': 0.6, 'normal': 0.3, 'relaxed': 0.1},
            'reasoning': 'Fallback rule used due to LLM failure.'
        }

    def update_state(self, results):
        strat_stats = {} # strat -> [income]
        
        self.day += 1
        income_values = []
        total_hours_values = []
        zone_counts = {}
        
        # Calculate Zone Stats for "Herding" (Global Ranking)
        zone_income_sums = {}
        zone_income_counts = {}
        
        for rid, res in results.items():
            z = res['zone']
            inc = res['income']
            zone_income_sums[z] = zone_income_sums.get(z, 0.0) + inc
            zone_income_counts[z] = zone_income_counts.get(z, 0) + 1
            
            agent = self.riders[rid]
            agent.last_income = res['income']
            agent.last_total_hours = res['total_hours']
            
            # Record history
            history_entry = {
                'day': self.day,
                'income': res['income'],
                'total_hours': res['total_hours'],
                'zone': res['zone'],
                'strategy': res['strategy']
            }
            agent.history.append(history_entry)
            agent.memory.append(history_entry) # Rolling memory
            
            income_values.append(res['income'])
            total_hours_values.append(res['total_hours'])
            zone_counts[res['zone']] = zone_counts.get(res['zone'], 0) + 1
            
            s = res['strategy']
            if s not in strat_stats: strat_stats[s] = []
            strat_stats[s].append(res['income'])
            
        # Broadcast "Top Zone"
        top_zone = 'Z1'
        max_avg = -1.0
        for z, s_inc in zone_income_sums.items():
            avg = s_inc / max(1, zone_income_counts[z])
            if avg > max_avg:
                max_avg = avg
                top_zone = z
        
        self.top_zone_yesterday = top_zone
        self.top_zone_income = max_avg
        
        stats_msg = []
        for s, incomes in strat_stats.items():
            if incomes:
                avg = sum(incomes)/len(incomes)
                stats_msg.append(f"- {s} strategy avg income: {avg:.2f}")
        self.last_day_stats = "\n".join(stats_msg)
        if income_values:
            income_mean = sum(income_values) / len(income_values)
            hours_mean = sum(total_hours_values) / len(total_hours_values) if total_hours_values else 0.0
            self.daily_income_mean.append(income_mean)
            self.daily_hours_mean.append(hours_mean)
            self.last_day_overview = f"avg_income: {income_mean:.2f}\navg_total_hours: {hours_mean:.2f}\nzone_counts: {json.dumps(zone_counts, ensure_ascii=False)}"
        if len(self.daily_income_mean) >= 2:
            delta_income = self.daily_income_mean[-1] - self.daily_income_mean[-2]
            delta_hours = self.daily_hours_mean[-1] - self.daily_hours_mean[-2]
            self.trend_summary = f"income_trend_delta: {delta_income:.2f}\nhours_trend_delta: {delta_hours:.2f}"

