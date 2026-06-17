import cv2
import time
from core.detector import TrafficDetector
from core.tracker import VehicleTracker
from core.state_machine import TrafficIntersectionEngine
from utils.geometry import SpatialZoneFilter

def run_intersection_pipeline(video_source: str | int = 0):
    """
    Central operational loop coordinating frame inference, localization mapping, and logic updates.
    Processes either an integer for webcam or a file path string for a recorded clip.
    """
    print("🚀 Initializing Traffic-CNN11 Core Ingestion Pipeline...")
    
    # Initialize Core Components
    detector = TrafficDetector()
    tracker = VehicleTracker()
    spatial_filter = SpatialZoneFilter()
    engine = TrafficIntersectionEngine()
    
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"❌ Error: Could not establish active stream context at source: {video_source}")
        return

    print("🟢 Pipeline successfully initialized. Processing frames...")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("🏁 End of active video stream reached or frame dropped.")
                break
                
            # Resize incoming stream frame to fit system resolution rules
            frame = cv2.resize(frame, (1280, 720))
            
            # 1. Run Machine Learning Inference
            raw_detections = detector.process_frame(frame)
            
            # 2. Map Temporal Tracking Vectors
            tracked_vehicles = tracker.update(raw_detections)
            
            # 3. Apply Spatial Filters and Aggregate State Weights
            lane_a_queue = {}
            lane_b_queue = {}
            emergency_detected = False
            emergency_lane = None
            
            for vehicle in tracked_vehicles:
                cls_name = vehicle["class"]
                bbox = vehicle["bbox"]
                
                # Match coordinate bounds to virtual intersection zones
                zone = spatial_filter.assign_zone(bbox)
                
                # Check for approaching Emergency Vehicle signatures
                if cls_name in ["ambulance", "fire_engine"]:
                    if "Lane_A" in zone:
                        emergency_detected = True
                        emergency_lane = "Lane_A"
                    elif "Lane_B" in zone:
                        emergency_detected = True
                        emergency_lane = "Lane_B"
                        
                # Tally active queues at the stop lines
                if zone == "Lane_A_Queue":
                    lane_a_queue[cls_name] = lane_a_queue.get(cls_name, 0) + 1
                elif zone == "Lane_B_Queue":
                    lane_b_queue[cls_name] = lane_b_queue.get(cls_name, 0) + 1

            # 4. Update the State Machine
            engine.update_lights(lane_a_queue, lane_b_queue, emergency_detected, emergency_lane)
            
            # Print diagnostic telemetry lines directly to console interface
            print(f"⏱️ Active Phase: {engine.active_lane} | State: {engine.current_state.name} | "
                  f"A-Queue: {engine.calculate_pcu(lane_a_queue):.1f} PCU | B-Queue: {engine.calculate_pcu(lane_b_queue):.1f} PCU", end="\r")
                  
    except KeyboardInterrupt:
        print("\n🛑 Pipeline manual shutdown command intercepted.")
    finally:
        cap.release()
        print("\n⚙️ System Ingestion Pipelines safely released and closed.")

if __name__ == "__main__":
    # Configured to look for your test clip inside data/sample_videos/
    run_intersection_pipeline(video_source="data/sample_videos/traffic_test.mp4")