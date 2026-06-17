import time
from enum import Enum
from config.settings import (
    MIN_GREEN_TIME, 
    MAX_GREEN_TIME, 
    AMBER_CLEARANCE_TIME, 
    GAP_OUT_VACANCY_WINDOW, 
    PCU_WEIGHTS
)

class LightState(Enum):
    GREEN = 1
    AMBER = 2
    RED = 3

class TrafficIntersectionEngine:
    def __init__(self):
        # Core State Tracking Registers
        self.active_lane = "Lane_A"
        self.current_state = LightState.GREEN
        self.state_start_time = time.time()
        self.last_vehicle_passed_time = time.time()
        self.preemption_active = False

    def calculate_pcu(self, vehicle_counts: dict) -> float:
        """
        Converts active localized classifications into Passenger Car Units (PCU).
        """
        total_pcu = 0.0
        for v_type, count in vehicle_counts.items():
            total_pcu += count * PCU_WEIGHTS.get(v_type, 1.0)
        return total_pcu

    def update_lights(self, lane_a_vehicles: dict, lane_b_vehicles: dict, emergency_detected: bool, emergency_lane: str | None = None):
        """
        Evaluates dynamic volumetric trends and emergency cues per system step.
        """
        current_time = time.time()
        elapsed_time = current_time - self.state_start_time
        
        # Rule 1: Emergency Vehicle Preemption Intercept Execution
        if emergency_detected and not self.preemption_active and emergency_lane is not None:
            self.preemption_active = True
            if self.active_lane != emergency_lane:
                self.current_state = LightState.AMBER
                self.state_start_time = current_time
                return

        if self.preemption_active:
            if self.active_lane == emergency_lane and self.current_state == LightState.GREEN:
                return  # Hold down green corridor indefinitely until tracking vector clears

        # Compute Passenger Car Unit Aggregations
        pcu_a = self.calculate_pcu(lane_a_vehicles)
        pcu_b = self.calculate_pcu(lane_b_vehicles)
        
        active_pcu = pcu_a if self.active_lane == "Lane_A" else pcu_b
        competing_pcu = pcu_b if self.active_lane == "Lane_A" else pcu_a
        competing_lane = "Lane_B" if self.active_lane == "Lane_A" else "Lane_A"

        # Rule 2: Active Signal Cycling Automation
        if self.current_state == LightState.GREEN:
            time_since_last_vehicle = current_time - self.last_vehicle_passed_time
            
            # Scenario A: 1 Bike vs 50 Cars -> Execute immediate Snap Green step-down
            if active_pcu <= 0.5 and competing_pcu > 10.0 and elapsed_time >= MIN_GREEN_TIME:
                self.current_state = LightState.AMBER
                self.state_start_time = current_time
                return
                
            # Scenario B: 100 vs 50 Vehicles -> Execute Gap-Out sequence
            if time_since_last_vehicle > GAP_OUT_VACANCY_WINDOW and elapsed_time >= MIN_GREEN_TIME and competing_pcu > 0:
                self.current_state = LightState.AMBER
                self.state_start_time = current_time
                return

            # Scenario C: Safety threshold cap achieved
            if elapsed_time >= MAX_GREEN_TIME:
                self.current_state = LightState.AMBER
                self.state_start_time = current_time
                return

        elif self.current_state == LightState.AMBER:
            if elapsed_time >= AMBER_CLEARANCE_TIME:
                # Handover phase target selection
                self.active_lane = emergency_lane if (self.preemption_active and emergency_lane) else competing_lane
                self.current_state = LightState.GREEN
                self.state_start_time = current_time
                
                if self.preemption_active and self.active_lane == emergency_lane:
                    self.preemption_active = False