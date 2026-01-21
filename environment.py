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
        # Apply Boom-Bust Demand Curve
        # Day 1-3: Demand Rise (1.0 -> 1.6) -> "Boom"
        # Day 4-7: Demand Fall (1.6 -> 1.0) -> "Bust"
        demand_multiplier = 1.0
        if self.day < 3:
            demand_multiplier = 1.0 + (self.day * 0.2) # 1.0, 1.2, 1.4
        else:
            # Day 3: 1.6
            # Day 4: 1.45
            # Day 5: 1.30
            # ...
            demand_multiplier = 1.6 - ((self.day - 3) * 0.15)
            demand_multiplier = max(0.8, demand_multiplier) # Don't go too low
            
        print(f"DEBUG: Day {self.day+1} Demand Multiplier: {demand_multiplier:.2f}")

        self.day += 1
        daily_total_demand = max(0, np.random.normal(self.base_demand * demand_multiplier, 15))

        results = {}
        daily_demand_met = 0
        
        # 1. Group riders by Zone
        zone_riders = {z: [] for z in self.zones.keys()}
        for rid, dec in strategies.items():
            zone_riders[dec['zone']].append({
                'id': rid,
                'strategy': dec['strategy'],
                # Base desired active hours (delivering)
                'wanted_active': 7.0 if dec['strategy'] == 'aggressive' else 5.0 if dec['strategy'] == 'normal' else 4.0
            })
            
        # 2. Process each Zone
        for z_name, riders in zone_riders.items():
            if not riders:
                continue
                
            # Zone Demand (in hours of delivery work available)
            z_demand = daily_total_demand * self.zones[z_name]['demand_ratio']
            
            # Crowding Factor for Wait Time
            # Involution Tuning: Make Wait Time explode more dramatically with crowding
            crowding_ratio = len(riders) / (z_demand + 1e-5)
            wait_penalty_factor = 50.0 + (self.day * 1.5) 
            avg_wait_time = 0.5 + (crowding_ratio ** 1.5 * wait_penalty_factor)
            
            # Dynamic Pricing (Involution):
            total_wanted_hours = sum(r['wanted_active'] for r in riders)
            supply_demand_ratio = total_wanted_hours / (z_demand + 1e-5)
            
            # Base price is 1.0. If Supply > 1.2 * Demand, price drops.
            # Mechanism: "Race to the bottom" - platform lowers price or riders accept lower paying orders
            unit_price = 1.0
            # Involution: Price drops faster if supply is high
            if supply_demand_ratio > 1.0:
                unit_price = (1.0 / supply_demand_ratio) ** 2.0 # Steeper drop
            # unit_price = unit_price * platform_factor # Removed old platform_factor logic to simplify
            
            # Calculate Weights
            total_weight = 0
            for r in riders:
                s = r['strategy']
                if s == 'aggressive': w = 10.0
                elif s == 'normal': w = 1.0
                else: w = 0.1
                r['weight'] = w * np.random.uniform(0.9, 1.1)
                total_weight += r['weight']
            
            # Unit Value (Income potential per weight unit)
            # This logic is a bit weird. Let's fix it.
            # Total Active Hours available = min(Total Wanted, z_demand)
            total_active_available = min(total_wanted_hours, z_demand)
            
            for r in riders:
                # 1. Allocate Income (Active Work Hours)
                # Share of active hours based on weight
                share = r['weight'] / total_weight if total_weight > 0 else 0
                active_hours = total_active_available * share
                
                # Income is proportional to Active Hours * Unit Price
                # Scale factor to make numbers look like currency (e.g. $10/hr base)
                income = active_hours * unit_price * 20.0 
                
                # 2. Calculate Wait Time
                my_wait = avg_wait_time * np.random.uniform(0.8, 1.2)
                
                total_hours = active_hours + my_wait
                
                results[r['id']] = {
                    'income': income,
                    'active_hours': active_hours,
                    'wait_hours': my_wait,
                    'total_hours': total_hours,
                    'zone': z_name,
                    'strategy': r['strategy']
                }
                daily_demand_met += active_hours
                
        return results, daily_total_demand
