import numpy as np

class SpatialZoneFilter:
    def __init__(self):
        """
        Defines polygon vertices for intersection zones on a 1280x720 video canvas.
        Format: List of (X, Y) pixel tuples.
        """
        self.zones = {
            "Lane_A_Queue": [(400, 500), (600, 500), (550, 720), (300, 720)],
            "Lane_A_Approach": [(420, 200), (580, 200), (600, 500), (400, 500)],
            "Lane_B_Queue": [(700, 500), (900, 500), (1000, 720), (750, 720)],
            "Lane_B_Approach": [(720, 200), (880, 200), (900, 500), (700, 500)]
        }

    def is_point_in_polygon(self, x: int, y: int, polygon: list) -> bool:
        """
        Ray-Casting Algorithm to determine spatial containment.
        Includes a safety check for horizontal lines to prevent division by zero.
        """
        n = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        # SAFETY CHECK: If the line is not horizontal, calculate intersection
                        if p1y != p2y:
                            xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or x <= xints:
                                inside = not inside
                        # If it is perfectly horizontal, bypass the division math entirely
                        elif p1x == p2x or x <= p1x:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def assign_zone(self, bbox: list) -> str:
        """
        Extracts the bottom-center coordinate of a bounding box [x1, y1, x2, y2]
        to evaluate zone positioning.
        """
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        cx = int((x1 + x2) / 2)
        cy = y2 
        
        for zone_name, polygon in self.zones.items():
            if self.is_point_in_polygon(cx, cy, polygon):
                return zone_name
        return "Outside_Intersection"