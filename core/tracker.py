import numpy as np

class VehicleTracker:
    def __init__(self):
        """
        Maintains unique object trajectories and vectors across successive frames.
        """
        self.next_id = 1
        # Stores {id: (last_known_cx, last_known_cy)}
        self.tracked_objects = {}

    def update(self, detections: list) -> list:
        """
        Matches incoming detection bounding boxes [x1, y1, x2, y2] to existing tracked elements
        using minimum Euclidean distance between centroids.
        """
        updated_tracks = []
        new_tracked_objects = {}

        for det in detections:
            bbox = det["bbox"]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            
            # Find the closest existing track
            matched_id = None
            min_dist = 50.0  # Pixel distance threshold matching cutoff
            
            for obj_id, centroid in self.tracked_objects.items():
                dist = np.linalg.norm(np.array([cx, cy]) - np.array(centroid))
                if dist < min_dist:
                    min_dist = dist
                    matched_id = obj_id
            
            if matched_id is None:
                matched_id = self.next_id
                self.next_id += 1
                
            new_tracked_objects[matched_id] = (cx, cy)
            
            # Append tracking ID assignment to our detection metadata dictionary
            track_data = det.copy()
            track_data["id"] = matched_id
            updated_tracks.append(track_data)
            
        self.tracked_objects = new_tracked_objects
        return updated_tracks