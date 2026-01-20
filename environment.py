import numpy as np
import random

class Environment:
    def __init__(self, n_riders=100, base_demand_hours=405):
        self.n_riders = n_riders
        self.base_demand = base_demand_hours 
        self.day = 0
        self.zones = {
            'Z1': {'demand_ratio': 0.22, 'capacity_factor': 1.0},
            'Z2': {'demand_ratio': 0.18, 'capacity_factor': 1.0},
            'Z3': {'demand_ratio': 0.12, 'capacity_factor': 1.0},
            'Z4': {'demand_ratio': 0.1, 'capacity_factor': 1.0},
            'Z5': {'demand_ratio': 0.08, 'capacity_factor': 1.0},
            'Z6': {'demand_ratio': 0.07, 'capacity_factor': 1.0},
            'Z7': {'demand_ratio': 0.07, 'capacity_factor': 1.0},
            'Z8': {'demand_ratio': 0.06, 'capacity_factor': 1.0},
            'Z9': {'demand_ratio': 0.05, 'capacity_factor': 1.0},
            'Z10': {'demand_ratio': 0.05, 'capacity_factor': 1.0}
        }
        
    def step(self, strategies):
        """
        strategies: dict mapping rider_id to {'zone': 'Z1'...'Z10', 'strategy': '...'}
        """
        self.day += 1
        if self.day <= 10:
            demand_multiplier = 0.9 + 0.03 * self.day
        elif self.day <= 20:
            demand_multiplier = 1.2 - 0.01 * (self.day - 10)
        else:
            demand_multiplier = 1.1 - 0.03 * (self.day - 20)
        demand_multiplier = max(0.7, min(1.3, demand_multiplier))
        daily_total_demand = max(0, np.random.normal(self.base_demand * demand_multiplier, 15))
        
        # 1. Group riders by Zone
        zone_riders = {z: [] for z in self.zones.keys()}
        for rid, dec in strategies.items():
            zone_riders[dec['zone']].append({
                'id': rid,
                'strategy': dec['strategy'],
                # Base desired active hours (delivering)
                'wanted_active': 7.0 if dec['strategy'] == 'aggressive' else 5.0 if dec['strategy'] == 'normal' else 4.0
            })
            
        results = {}
        
        total_wanted_all = 0
        for z_name, riders in zone_riders.items():
            for r in riders:
                total_wanted_all += r['wanted_active']
        global_ratio = total_wanted_all / (daily_total_demand + 1e-5)
        platform_factor = 1.0
        if global_ratio > 1.0:
            platform_factor = 1.05 / (global_ratio ** 1.35)
        time_factor = 1.0
        if self.day > 12:
            time_factor = max(0.75, 1.0 - 0.02 * (self.day - 12))
        platform_factor = max(0.3, min(1.0, platform_factor * time_factor))
        
        # 2. Process each Zone
        for z_name, riders in zone_riders.items():
            if not riders:
                continue
                
            # Zone Demand (in hours of delivery work available)
            z_demand = daily_total_demand * self.zones[z_name]['demand_ratio']
            
            # Calculate Weights
            total_weight = 0
            for r in riders:
                s = r['strategy']
                if s == 'aggressive': w = 10.0
                elif s == 'normal': w = 1.0
                else: w = 0.1
                
                # Add noise
                r['weight'] = w * np.random.uniform(0.9, 1.1)
                total_weight += r['weight']
            
            # Unit Value (Income potential per weight unit)
            unit_value = z_demand / total_weight if total_weight > 0 else 0
            
            # Crowding Factor for Wait Time
            # Assume optimal density is 50 riders for 400h demand? 
            # Let's say: Wait Time increases with Rider/Demand ratio.
            # If Demand is high and Riders low -> Wait is low.
            # If Demand is fixed and Riders high -> Wait is high.
            
            # Base Wait: 0.5 hours (transition, breaks)
            # Crowding Penalty: (N_Riders / z_demand) * Constant
            # e.g. 100 riders / 320h = 0.3. 
            # If 100 riders / 80h = 1.25.
            
            # Involution Tuning: Make Wait Time explode more dramatically with crowding
            crowding_ratio = len(riders) / (z_demand + 1e-5)
            # Was: wait_penalty_factor = 30.0 + (self.day * 0.6)
            # Now: Make it quadratic or steeper
            wait_penalty_factor = 50.0 + (self.day * 1.5) 
            
            avg_wait_time = 0.5 + (crowding_ratio ** 1.5 * wait_penalty_factor)
            
            # Dynamic Pricing (Involution):
            # Calculate Supply/Demand Ratio
            total_wanted_hours = sum(r['wanted_active'] for r in riders)
            supply_demand_ratio = total_wanted_hours / (z_demand + 1e-5)
            
            # Base price is 1.0. If Supply > 1.2 * Demand, price drops.
            # Mechanism: "Race to the bottom" - platform lowers price or riders accept lower paying orders
            unit_price = 1.0
            # Involution: Price drops faster if supply is high
            if supply_demand_ratio > 1.0:
                unit_price = (1.0 / supply_demand_ratio) ** 2.0 # Steeper drop
            unit_price = unit_price * platform_factor
            
            for r in riders:
                # 1. Allocate Income (Active Work Hours)
                raw_active = unit_value * r['weight']
                active_hours = min(raw_active, r['wanted_active'])
                
                # Income is proportional to Active Hours * Unit Price
                income = active_hours * unit_price
                
                # 2. Calculate Wait Time
                # Aggressive riders might wait LONGER to get those orders?
                # Or maybe wait time is shared. Let's keep it shared + noise.
                my_wait = avg_wait_time * np.random.uniform(0.8, 1.2)
                
                # If you got very little work, you probably spent ALL time waiting/idling.
                # "Part of waiting is not counted as work"?
                # User said: "Waiting for orders ... need to increase work hours"
                # So Total Hours = Active + Wait.
                
                total_hours = active_hours + my_wait
                
                results[r['id']] = {
                    'income': income,
                    'active_hours': active_hours,
                    'wait_hours': my_wait,
                    'total_hours': total_hours,
                    'zone': z_name,
                    'strategy': r['strategy']
                }
                
        return results, daily_total_demand
        
        # Fill missing
        for rid in strategies.keys():
            if rid not in results:
                results[rid] = {'hours': 0, 'strategy': strategies[rid], 'wanted': 0}
                
        return results, daily_demand
