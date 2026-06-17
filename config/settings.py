# --- Intersection Timing Thresholds (Seconds) ---
MIN_GREEN_TIME = 5.0          # Safe minimum clearance window for low-weight vehicles
MAX_GREEN_TIME = 60.0         # Hard ceiling to avoid starving any lane indefinitely
AMBER_CLEARANCE_TIME = 3.0    # Yellow transition period before switching phases
GAP_OUT_VACANCY_WINDOW = 2.5  # Maximum gap allowed between vehicles before cutting green short

# --- Passenger Car Unit (PCU) Conversion Weights ---
PCU_WEIGHTS = {
    'motorcycle': 0.5,
    'bicycle': 0.5,
    'car': 1.0,
    'truck': 3.0,
    'bus': 3.0,
    'ambulance': 1.0,         # Core emergency behavior is triggered by tracking overrides
    'fire_engine': 1.0
}

# --- Frame Configuration Parameters ---
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720