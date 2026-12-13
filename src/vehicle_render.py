"""Realistic 2D Top-Down Vehicle Sprite Renderer for Dhaka Mixed-Traffic Simulation.

Renders visually distinct vehicles:
1. Auto Rickshaw / CNG (iconic green body, yellow canopy, three wheels, side mesh)
2. Bus (long commuter coach with windows, roof vents, headlights, taillights)
3. Car (aerodynamic sedan with windshield, roof, mirrors, headlights)
4. Motorbike (slim motorcycle with visible tires, handlebars, rider wearing helmet)
5. Rickshaw (traditional pedal cycle-rickshaw with decorative hood and puller)
6. Truck (cargo bed, cab, front windshield)
"""

from typing import List, Tuple
import cv2
import numpy as np


def draw_vehicle_sprite(frame: np.ndarray, bbox: List[float], class_name: str, dy: float = 1.0) -> None:
    """Draw an authentic top-down visual vehicle onto the frame within the bounding box."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w = max(14, x2 - x1)
    h = max(14, y2 - y1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    # Heading: moving downwards (dy >= 0) or upwards (dy < 0)
    facing_down = (dy >= 0)

    # 1. Soft Road Shadow under vehicle
    cv2.ellipse(frame, (cx, cy + 3), (w // 2 + 3, h // 2 + 3), 0, 0, 360, (20, 20, 20), -1)

    cname = class_name.lower().replace("-", " ").replace("_", " ")

    # -------------------------------------------------------------
    # 1. AUTO RICKSHAW / CNG (Iconic Dhaka Green Three-Wheeler)
    # -------------------------------------------------------------
    if "auto rickshaw" in cname or "cng" in cname or "three wheeler" in cname:
        # Tapered nose at front, wider at rear
        if facing_down:
            nose_y = y1
            rear_y = y2
            nose_w = int(w * 0.28)
            rear_w = int(w * 0.44)
            pts = np.array([
                [cx - nose_w, nose_y + int(h * 0.15)],
                [cx, nose_y],
                [cx + nose_w, nose_y + int(h * 0.15)],
                [cx + rear_w, rear_y - 2],
                [cx - rear_w, rear_y - 2],
            ], dtype=np.int32)
        else:
            nose_y = y2
            rear_y = y1
            nose_w = int(w * 0.28)
            rear_w = int(w * 0.44)
            pts = np.array([
                [cx - nose_w, nose_y - int(h * 0.15)],
                [cx, nose_y],
                [cx + nose_w, nose_y - int(h * 0.15)],
                [cx + rear_w, rear_y + 2],
                [cx - rear_w, rear_y + 2],
            ], dtype=np.int32)

        # Wheels: 1 front wheel, 2 rear wheels
        front_wheel_y = (y1 + int(h * 0.08)) if facing_down else (y2 - int(h * 0.08))
        rear_wheel_y = (y2 - int(h * 0.15)) if facing_down else (y1 + int(h * 0.15))
        cv2.rectangle(frame, (cx - 3, front_wheel_y - 5), (cx + 3, front_wheel_y + 5), (10, 10, 10), -1)
        cv2.rectangle(frame, (x1, rear_wheel_y - 7), (x1 + 6, rear_wheel_y + 7), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - 6, rear_wheel_y - 7), (x2, rear_wheel_y + 7), (10, 10, 10), -1)

        # Green Chassis
        cv2.fillPoly(frame, [pts], (35, 145, 30))
        cv2.polylines(frame, [pts], True, (15, 80, 15), 2)

        # Yellow / Black Canvas Canopy Roof (Middle to Rear)
        canopy_y1 = (y1 + int(h * 0.35)) if facing_down else (y1 + int(h * 0.05))
        canopy_y2 = (y2 - int(h * 0.05)) if facing_down else (y1 + int(h * 0.65))
        cv2.rectangle(frame, (cx - int(w * 0.38), canopy_y1), (cx + int(w * 0.38), canopy_y2), (0, 205, 235), -1)
        cv2.rectangle(frame, (cx - int(w * 0.38), canopy_y1), (cx + int(w * 0.38), canopy_y2), (0, 140, 170), 1)

        # Front Windshield
        ws_y = (y1 + int(h * 0.20)) if facing_down else (y2 - int(h * 0.20))
        cv2.ellipse(frame, (cx, ws_y), (int(w * 0.22), 4), 0, 0, 360, (70, 60, 50), -1)

        # Side safety grill lines
        for offset in range(-int(w * 0.28), int(w * 0.28), 6):
            gy1 = canopy_y1 + 4
            gy2 = canopy_y2 - 4
            cv2.line(frame, (cx + offset, gy1), (cx + offset, gy2), (40, 40, 40), 1)

        # Headlight & Taillights
        if facing_down:
            cv2.circle(frame, (cx, y1 + 3), 3, (0, 255, 255), -1)
            cv2.circle(frame, (x1 + 6, y2 - 3), 2, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y2 - 3), 2, (0, 0, 255), -1)
        else:
            cv2.circle(frame, (cx, y2 - 3), 3, (0, 255, 255), -1)
            cv2.circle(frame, (x1 + 6, y1 + 3), 2, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y1 + 3), 2, (0, 0, 255), -1)

    # -------------------------------------------------------------
    # 2. BUS (Dhaka City Commuter Bus)
    # -------------------------------------------------------------
    elif "bus" in cname:
        # 4 Wheels
        cv2.rectangle(frame, (x1 - 1, y1 + int(h * 0.15)), (x1 + 4, y1 + int(h * 0.30)), (15, 15, 15), -1)
        cv2.rectangle(frame, (x2 - 4, y1 + int(h * 0.15)), (x2 + 1, y1 + int(h * 0.30)), (15, 15, 15), -1)
        cv2.rectangle(frame, (x1 - 1, y2 - int(h * 0.30)), (x1 + 4, y2 - int(h * 0.15)), (15, 15, 15), -1)
        cv2.rectangle(frame, (x2 - 4, y2 - int(h * 0.30)), (x2 + 1, y2 - int(h * 0.15)), (15, 15, 15), -1)

        # Bus Body (Royal Blue with Crimson stripe)
        cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (180, 70, 20), -1)
        cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (110, 40, 10), 2)

        # White roof top panel
        cv2.rectangle(frame, (x1 + 8, y1 + 14), (x2 - 8, y2 - 14), (220, 220, 220), -1)
        # Roof vents / AC pod
        cv2.rectangle(frame, (cx - 10, cy - 15), (cx + 10, cy + 15), (160, 160, 160), -1)
        cv2.rectangle(frame, (cx - 10, cy - 15), (cx + 10, cy + 15), (100, 100, 100), 1)

        # Front Windshield (Tinted glass)
        if facing_down:
            cv2.rectangle(frame, (x1 + 6, y1 + 5), (x2 - 6, y1 + 15), (65, 55, 45), -1)
            cv2.rectangle(frame, (x1 + 6, y2 - 12), (x2 - 6, y2 - 5), (65, 55, 45), -1)
            # Headlights
            cv2.circle(frame, (x1 + 6, y1 + 3), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x2 - 6, y1 + 3), 3, (180, 255, 255), -1)
            # Taillights
            cv2.circle(frame, (x1 + 6, y2 - 3), 3, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y2 - 3), 3, (0, 0, 255), -1)
        else:
            cv2.rectangle(frame, (x1 + 6, y2 - 15), (x2 - 6, y2 - 5), (65, 55, 45), -1)
            cv2.rectangle(frame, (x1 + 6, y1 + 5), (x2 - 6, y1 + 12), (65, 55, 45), -1)
            cv2.circle(frame, (x1 + 6, y2 - 3), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x2 - 6, y2 - 3), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x1 + 6, y1 + 3), 3, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y1 + 3), 3, (0, 0, 255), -1)

        # Passenger Windows (Side slats)
        step = max(8, h // 6)
        for wy in range(y1 + 18, y2 - 18, step):
            cv2.rectangle(frame, (x1 + 3, wy), (x1 + 6, wy + step - 3), (40, 35, 30), -1)
            cv2.rectangle(frame, (x2 - 6, wy), (x2 - 3, wy + step - 3), (40, 35, 30), -1)

    # -------------------------------------------------------------
    # 3. MOTORBIKE / MOTORCYCLE (with Rider & Helmet)
    # -------------------------------------------------------------
    elif "motorbike" in cname or "motorcycle" in cname or "scooter" in cname:
        # Tires (Front and Rear extending out slightly)
        tire_w = 4
        tire_len = max(6, int(h * 0.22))
        cv2.rectangle(frame, (cx - tire_w // 2, y1), (cx + tire_w // 2, y1 + tire_len), (10, 10, 10), -1)
        cv2.rectangle(frame, (cx - tire_w // 2, y2 - tire_len), (cx + tire_w // 2, y2), (10, 10, 10), -1)

        # Slim motorcycle body frame
        cv2.line(frame, (cx, y1 + tire_len), (cx, y2 - tire_len), (80, 80, 80), 5)
        cv2.line(frame, (cx, y1 + tire_len + 3), (cx, y2 - tire_len - 3), (20, 20, 180), 3)

        # Handlebars
        bar_y = (y1 + int(h * 0.28)) if facing_down else (y2 - int(h * 0.28))
        bar_span = max(8, int(w * 0.38))
        cv2.line(frame, (cx - bar_span, bar_y), (cx + bar_span, bar_y), (180, 180, 180), 2)
        cv2.circle(frame, (cx - bar_span, bar_y), 2, (10, 10, 10), -1)
        cv2.circle(frame, (cx + bar_span, bar_y), 2, (10, 10, 10), -1)

        # Rider Shoulders / Torso
        rider_y = cy
        cv2.ellipse(frame, (cx, rider_y), (max(6, int(w * 0.30)), max(6, int(h * 0.18))), 0, 0, 360, (30, 70, 130), -1)

        # Rider Helmet (Bright Orange / Yellow helmet with dark visor)
        cv2.circle(frame, (cx, rider_y - (2 if facing_down else -2)), max(4, int(w * 0.18)), (0, 130, 240), -1)
        visor_y = (rider_y - 4) if facing_down else (rider_y + 4)
        cv2.ellipse(frame, (cx, visor_y), (max(3, int(w * 0.14)), 2), 0, 0, 360, (20, 20, 20), -1)

        # Headlight / Taillight
        if facing_down:
            cv2.circle(frame, (cx, y1 + 1), 2, (200, 255, 255), -1)
            cv2.circle(frame, (cx, y2 - 1), 2, (0, 0, 255), -1)
        else:
            cv2.circle(frame, (cx, y2 - 1), 2, (200, 255, 255), -1)
            cv2.circle(frame, (cx, y1 + 1), 2, (0, 0, 255), -1)

    # -------------------------------------------------------------
    # 4. RICKSHAW (Dhaka Pedal Cycle-Rickshaw)
    # -------------------------------------------------------------
    elif "rickshaw" in cname and "auto" not in cname:
        # Front cycle wheel
        if facing_down:
            front_y = y1
            rear_y = y2
        else:
            front_y = y2
            rear_y = y1

        # Cycle front tire
        cv2.line(frame, (cx, front_y), (cx, front_y + (8 if facing_down else -8)), (10, 10, 10), 2)
        # Handlebar
        h_y = front_y + (9 if facing_down else -9)
        cv2.line(frame, (cx - 10, h_y), (cx + 10, h_y), (190, 190, 190), 2)

        # Puller (Driver) Torso & Head
        puller_y = front_y + (16 if facing_down else -16)
        cv2.circle(frame, (cx, puller_y), 5, (120, 160, 200), -1)  # shirt
        cv2.circle(frame, (cx, puller_y), 3, (80, 120, 160), -1)   # head

        # Rear Axle and 2 Spoked Wheels
        axle_y = rear_y - (6 if facing_down else -6)
        cv2.line(frame, (x1 + 3, axle_y), (x2 - 3, axle_y), (80, 80, 80), 2)
        cv2.rectangle(frame, (x1, axle_y - 6), (x1 + 4, axle_y + 6), (15, 15, 15), -1)
        cv2.rectangle(frame, (x2 - 4, axle_y - 6), (x2, axle_y + 6), (15, 15, 15), -1)

        # Passenger Carriage & Rickshaw Art Hood (Canopy)
        canopy_y1 = (puller_y + 4) if facing_down else (axle_y + 2)
        canopy_y2 = (rear_y - 2) if facing_down else (puller_y - 4)
        cv2.rectangle(frame, (cx - int(w * 0.36), min(canopy_y1, canopy_y2)),
                      (cx + int(w * 0.36), max(canopy_y1, canopy_y2)), (180, 30, 200), -1)  # Vivid Pink Hood
        # Rickshaw hood yellow pleat fold lines
        for offset_y in range(min(canopy_y1, canopy_y2), max(canopy_y1, canopy_y2), 5):
            cv2.line(frame, (cx - int(w * 0.34), offset_y), (cx + int(w * 0.34), offset_y), (0, 215, 255), 1)

    # -------------------------------------------------------------
    # 5. AMBULANCE (White Emergency Vehicle with Red Cross & Flashing Light)
    # -------------------------------------------------------------
    elif "ambulance" in cname:
        # White Boxy Body
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (245, 245, 245), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (180, 180, 180), 2)
        # Red Side Stripe
        cv2.line(frame, (x1 + 4, cy), (x2 - 4, cy), (30, 30, 220), 3)
        # Large Red Medical Cross on Roof
        cr_len = max(6, int(w * 0.22))
        cv2.line(frame, (cx - cr_len, cy), (cx + cr_len, cy), (0, 0, 240), 4)
        cv2.line(frame, (cx, cy - cr_len), (cx, cy + cr_len), (0, 0, 240), 4)
        # Flashing Blue/Red Emergency Beacon on Cab
        siren_y = (y1 + int(h * 0.20)) if facing_down else (y2 - int(h * 0.20))
        cv2.circle(frame, (cx - 7, siren_y), 4, (240, 50, 50), -1)   # Red strobe
        cv2.circle(frame, (cx + 7, siren_y), 4, (240, 150, 0), -1)  # Blue strobe
        # Front Windshield
        ws_y1 = (y1 + int(h * 0.12)) if facing_down else (y2 - int(h * 0.25))
        ws_y2 = (y1 + int(h * 0.25)) if facing_down else (y2 - int(h * 0.12))
        cv2.rectangle(frame, (x1 + int(w * 0.15), min(ws_y1, ws_y2)), (x2 - int(w * 0.15), max(ws_y1, ws_y2)), (60, 55, 50), -1)

    # -------------------------------------------------------------
    # 6. POLICE CAR (White/Navy Cruiser with Roof Siren Lightbar)
    # -------------------------------------------------------------
    elif "police" in cname:
        # Sedan Body (Navy Blue & White)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (120, 40, 20), -1) # Dark navy
        # White doors / center roof
        cv2.rectangle(frame, (x1 + 5, y1 + int(h * 0.25)), (x2 - 5, y2 - int(h * 0.25)), (240, 240, 240), -1)
        # Roof Lightbar (Red + Blue Emergency LED Bar)
        siren_y = cy
        cv2.rectangle(frame, (cx - 10, siren_y - 3), (cx, siren_y + 3), (0, 0, 240), -1) # Red
        cv2.rectangle(frame, (cx, siren_y - 3), (cx + 10, siren_y + 3), (240, 80, 0), -1) # Blue
        # Windshield
        ws_y1 = (y1 + int(h * 0.18)) if facing_down else (y2 - int(h * 0.30))
        ws_y2 = (y1 + int(h * 0.30)) if facing_down else (y2 - int(h * 0.18))
        cv2.rectangle(frame, (x1 + int(w * 0.16), min(ws_y1, ws_y2)), (x2 - int(w * 0.16), max(ws_y1, ws_y2)), (50, 45, 40), -1)

    # -------------------------------------------------------------
    # 7. HUMAN HAULER / LEGUNA (Dhaka's Iconic Public Transport)
    # -------------------------------------------------------------
    elif "human" in cname or "hauler" in cname or "leguna" in cname:
        # Teal / Turquoise Body
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (140, 150, 30), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (90, 100, 20), 2)
        # Front Cab
        cab_y1 = y1 if facing_down else (y2 - int(h * 0.35))
        cab_y2 = (y1 + int(h * 0.35)) if facing_down else y2
        cv2.rectangle(frame, (x1 + 4, min(cab_y1, cab_y2)), (x2 - 4, max(cab_y1, cab_y2)), (110, 120, 25), -1)
        # Open Passenger Bed with Railings & Two Side Benches
        bed_y1 = (y1 + int(h * 0.38)) if facing_down else y1 + 4
        bed_y2 = y2 - 4 if facing_down else (y1 + int(h * 0.62))
        cv2.rectangle(frame, (x1 + int(w * 0.20), min(bed_y1, bed_y2)), (x2 - int(w * 0.20), max(bed_y1, bed_y2)), (40, 40, 40), -1) # Dark interior aisle
        # Side benches (yellow/brown cushions)
        cv2.line(frame, (x1 + int(w * 0.14), min(bed_y1, bed_y2)), (x1 + int(w * 0.14), max(bed_y1, bed_y2)), (30, 100, 180), 3)
        cv2.line(frame, (x2 - int(w * 0.14), min(bed_y1, bed_y2)), (x2 - int(w * 0.14), max(bed_y1, bed_y2)), (30, 100, 180), 3)
        # Overhead luggage roof rack bars
        for bar_y in range(min(bed_y1, bed_y2), max(bed_y1, bed_y2), 10):
            cv2.line(frame, (x1 + 3, bar_y), (x2 - 3, bar_y), (180, 180, 180), 1)

    # -------------------------------------------------------------
    # 8. TRUCK / LORRY (Heavy Freight Cargo Transport)
    # -------------------------------------------------------------
    elif "truck" in cname or "lorry" in cname or "garbage" in cname:
        # Separate Front Cab and Rear Cargo Bed
        if facing_down:
            cab_y1, cab_y2 = y1 + 3, y1 + int(h * 0.32)
            bed_y1, bed_y2 = y1 + int(h * 0.36), y2 - 3
        else:
            cab_y1, cab_y2 = y2 - int(h * 0.32), y2 - 3
            bed_y1, bed_y2 = y1 + 3, y2 - int(h * 0.36)

        # 6 Heavy Wheels
        cv2.rectangle(frame, (x1, y1 + int(h * 0.10)), (x1 + 5, y1 + int(h * 0.10) + 12), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - 5, y1 + int(h * 0.10)), (x2, y1 + int(h * 0.10) + 12), (10, 10, 10), -1)
        cv2.rectangle(frame, (x1, y2 - int(h * 0.28)), (x1 + 5, y2 - int(h * 0.28) + 12), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - 5, y2 - int(h * 0.28)), (x2, y2 - int(h * 0.28) + 12), (10, 10, 10), -1)
        cv2.rectangle(frame, (x1, y2 - int(h * 0.14)), (x1 + 5, y2 - int(h * 0.14) + 12), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - 5, y2 - int(h * 0.14)), (x2, y2 - int(h * 0.14) + 12), (10, 10, 10), -1)

        # Front Cab (Vibrant Orange / Yellow)
        cv2.rectangle(frame, (x1 + 3, min(cab_y1, cab_y2)), (x2 - 3, max(cab_y1, cab_y2)), (0, 140, 230), -1)
        cv2.rectangle(frame, (x1 + 3, min(cab_y1, cab_y2)), (x2 - 3, max(cab_y1, cab_y2)), (0, 100, 180), 2)
        # Cab Windshield
        ws_y1 = min(cab_y1, cab_y2) + 4
        ws_y2 = min(cab_y1, cab_y2) + int(abs(cab_y2 - cab_y1) * 0.45)
        cv2.rectangle(frame, (x1 + int(w * 0.16), ws_y1), (x2 - int(w * 0.16), ws_y2), (50, 45, 40), -1)

        # Large Wooden Cargo Bed (Khaki / Olive Brown)
        cv2.rectangle(frame, (x1 + 2, min(bed_y1, bed_y2)), (x2 - 2, max(bed_y1, bed_y2)), (40, 80, 130), -1)
        cv2.rectangle(frame, (x1 + 2, min(bed_y1, bed_y2)), (x2 - 2, max(bed_y1, bed_y2)), (30, 60, 100), 2)
        # Cargo wooden plank lines
        for plank_x in range(x1 + 10, x2 - 5, 10):
            cv2.line(frame, (plank_x, min(bed_y1, bed_y2) + 2), (plank_x, max(bed_y1, bed_y2) - 2), (25, 55, 90), 1)

    # -------------------------------------------------------------
    # 9. PICKUP / UTILITY TRUCK
    # -------------------------------------------------------------
    elif "pickup" in cname or "van" in cname or "minivan" in cname:
        # Silver / Grey Pickup Body
        if facing_down:
            cab_y1, cab_y2 = y1 + 3, y1 + int(h * 0.45)
            bed_y1, bed_y2 = y1 + int(h * 0.45), y2 - 3
        else:
            cab_y1, cab_y2 = y2 - int(h * 0.45), y2 - 3
            bed_y1, bed_y2 = y1 + 3, y2 - int(h * 0.45)

        # Cab (Silver)
        cv2.rectangle(frame, (x1 + 3, min(cab_y1, cab_y2)), (x2 - 3, max(cab_y1, cab_y2)), (180, 180, 180), -1)
        # Bed (Dark Gray interior)
        cv2.rectangle(frame, (x1 + 4, min(bed_y1, bed_y2)), (x2 - 4, max(bed_y1, bed_y2)), (70, 70, 70), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (120, 120, 120), 2)

    # -------------------------------------------------------------
    # 10. BICYCLE
    # -------------------------------------------------------------
    elif "bicycle" in cname or "cycle" in cname:
        # Thin bicycle wheels
        cv2.line(frame, (cx, y1 + 4), (cx, y1 + 12), (10, 10, 10), 2)
        cv2.line(frame, (cx, y2 - 12), (cx, y2 - 4), (10, 10, 10), 2)
        cv2.line(frame, (cx, y1 + 12), (cx, y2 - 12), (60, 60, 60), 2) # Frame bar
        # Cyclist
        cv2.circle(frame, (cx, cy), 4, (180, 80, 40), -1)
        # Handlebar
        cv2.line(frame, (cx - 7, y1 + 13), (cx + 7, y1 + 13), (160, 160, 160), 2)

    # -------------------------------------------------------------
    # 11. ARMY VEHICLE (Military Olive Drab Heavy Transport)
    # -------------------------------------------------------------
    elif "army" in cname or "military" in cname:
        # Camouflage Olive Drab Heavy Body
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (35, 75, 45), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (20, 50, 30), 2)
        # Military Camo Patches
        cv2.ellipse(frame, (cx - 10, cy - 10), (12, 8), 45, 0, 360, (25, 55, 35), -1)
        cv2.ellipse(frame, (cx + 10, cy + 12), (10, 6), 30, 0, 360, (45, 95, 55), -1)
        # White Military Identification Star on Roof
        cv2.circle(frame, (cx, cy), 5, (220, 220, 220), 1)
        # Heavy Reinforced Bumper
        bump_y = y1 if facing_down else y2
        cv2.line(frame, (x1, bump_y), (x2, bump_y), (10, 10, 10), 4)

    # -------------------------------------------------------------
    # 12. TAXI (Yellow Commercial Cab with Roof 'TAXI' Sign)
    # -------------------------------------------------------------
    elif "taxi" in cname or "cab" in cname:
        # Yellow Sedan Body
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (0, 215, 255), -1) # Yellow
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (0, 160, 200), 2)
        # Black-and-White Checker Stripe across doors
        cv2.line(frame, (x1 + 4, cy), (x2 - 4, cy), (20, 20, 20), 3)
        # Illuminated Yellow/Black Roof TAXI Sign
        cv2.rectangle(frame, (cx - 12, cy - 4), (cx + 12, cy + 4), (0, 0, 0), -1)
        cv2.rectangle(frame, (cx - 10, cy - 3), (cx + 10, cy + 3), (0, 230, 255), -1)

    # -------------------------------------------------------------
    # 13. GARBAGE VAN (Municipal Waste Compactor Truck)
    # -------------------------------------------------------------
    elif "garbage" in cname:
        # Bright Orange Cab & Dark Green Dumpster Bed
        if facing_down:
            cab_y1, cab_y2 = y1 + 3, y1 + int(h * 0.30)
            bed_y1, bed_y2 = y1 + int(h * 0.32), y2 - 3
        else:
            cab_y1, cab_y2 = y2 - int(h * 0.30), y2 - 3
            bed_y1, bed_y2 = y1 + 3, y2 - int(h * 0.32)
        # Cab (Municipal Orange)
        cv2.rectangle(frame, (x1 + 3, min(cab_y1, cab_y2)), (x2 - 3, max(cab_y1, cab_y2)), (0, 120, 240), -1)
        # Big Waste Container (Forest Green)
        cv2.rectangle(frame, (x1 + 2, min(bed_y1, bed_y2)), (x2 - 2, max(bed_y1, bed_y2)), (40, 110, 40), -1)
        cv2.rectangle(frame, (x1 + 2, min(bed_y1, bed_y2)), (x2 - 2, max(bed_y1, bed_y2)), (20, 70, 20), 2)

    # -------------------------------------------------------------
    # 14. MINIBUS / COASTER
    # -------------------------------------------------------------
    elif "minibus" in cname or "coaster" in cname:
        # Compact Bus (White with Blue Stripe)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (240, 240, 240), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (180, 50, 20), 2)
        # Blue Waistline Stripe
        cv2.line(frame, (x1 + 4, cy), (x2 - 4, cy), (220, 100, 20), 3)
        # Tinted Passenger Glass Windows
        cv2.rectangle(frame, (x1 + 5, y1 + int(h * 0.22)), (x2 - 5, y2 - int(h * 0.22)), (50, 45, 40), -1)

    # -------------------------------------------------------------
    # 15. MINIVAN / MICROBUS (Noah / Hiace)
    # -------------------------------------------------------------
    elif "minivan" in cname or "micro" in cname or "van" in cname:
        # Pearl White Microbus Body
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (235, 235, 235), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (170, 170, 170), 2)
        # Dark Panoramic Side Windows
        cv2.rectangle(frame, (x1 + 5, y1 + int(h * 0.20)), (x2 - 5, y2 - int(h * 0.20)), (45, 40, 35), -1)
        cv2.rectangle(frame, (x1 + 7, y1 + int(h * 0.25)), (x2 - 7, y2 - int(h * 0.25)), (220, 220, 220), -1) # Roof

    # -------------------------------------------------------------
    # 16. SCOOTER (Step-through City Scooter)
    # -------------------------------------------------------------
    elif "scooter" in cname:
        # Slim Scooter Body with footboard
        cv2.line(frame, (cx, y1 + 4), (cx, y2 - 4), (200, 50, 50), 3) # Red frame
        # Rider
        cv2.circle(frame, (cx, cy), 5, (230, 200, 50), -1)
        # Front Handlebar & Shield
        cv2.line(frame, (cx - 8, y1 + 8), (cx + 8, y1 + 8), (180, 180, 180), 2)

    # -------------------------------------------------------------
    # 17. THREE WHEELERS (Easybike / Mishuk / Battery Auto)
    # -------------------------------------------------------------
    elif "three" in cname or "easy" in cname or "mishuk" in cname:
        # Blue / Silver Battery Easybike
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (210, 120, 30), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (160, 80, 20), 2)
        # Canopy Roof
        cv2.rectangle(frame, (x1 + 6, y1 + 6), (x2 - 6, y2 - 6), (240, 240, 240), -1)

    # -------------------------------------------------------------
    # 18. WHEELBARROW / HANDCART (Dhaka Traditional Thelagari)
    # -------------------------------------------------------------
    elif "wheelbarrow" in cname or "cart" in cname or "thelagari" in cname:
        # Wooden Handcart Platform
        cv2.rectangle(frame, (x1 + 4, y1 + 8), (x2 - 4, y2 - 8), (35, 75, 120), -1) # Wood brown
        # Two Large Outer Wooden/Iron Wheels
        cv2.line(frame, (x1 + 1, cy - 10), (x1 + 1, cy + 10), (10, 10, 10), 3)
        cv2.line(frame, (x2 - 1, cy - 10), (x2 - 1, cy + 10), (10, 10, 10), 3)
        # Laborer / Puller
        puller_y = (y1 + 4) if facing_down else (y2 - 4)
        cv2.circle(frame, (cx, puller_y), 4, (140, 180, 220), -1)

    # -------------------------------------------------------------
    # 19. SUV / JEEP
    # -------------------------------------------------------------
    elif "suv" in cname or "jeep" in cname:
        # Obsidian Dark SUV with Roof Rails
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (35, 35, 40), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (60, 60, 70), 2)
        # Roof Rack Rails
        cv2.line(frame, (x1 + 8, y1 + int(h * 0.20)), (x1 + 8, y2 - int(h * 0.20)), (190, 190, 190), 2)
        cv2.line(frame, (x2 - 8, y1 + int(h * 0.20)), (x2 - 8, y2 - int(h * 0.20)), (190, 190, 190), 2)
        # Windshields
        ws_y1 = (y1 + int(h * 0.18)) if facing_down else (y2 - int(h * 0.28))
        ws_y2 = (y1 + int(h * 0.28)) if facing_down else (y2 - int(h * 0.18))
        cv2.rectangle(frame, (x1 + int(w * 0.16), min(ws_y1, ws_y2)), (x2 - int(w * 0.16), max(ws_y1, ws_y2)), (20, 20, 20), -1)

    # -------------------------------------------------------------
    # 20. CAR / SEDAN (Default)
    # -------------------------------------------------------------
    else:
        # 4 Wheels
        wheel_w = 4
        wheel_h = max(8, int(h * 0.18))
        cv2.rectangle(frame, (x1, y1 + int(h * 0.15)), (x1 + wheel_w, y1 + int(h * 0.15) + wheel_h), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - wheel_w, y1 + int(h * 0.15)), (x2, y1 + int(h * 0.15) + wheel_h), (10, 10, 10), -1)
        cv2.rectangle(frame, (x1, y2 - int(h * 0.15) - wheel_h), (x1 + wheel_w, y2 - int(h * 0.15)), (10, 10, 10), -1)
        cv2.rectangle(frame, (x2 - wheel_w, y2 - int(h * 0.15) - wheel_h), (x2, y2 - int(h * 0.15)), (10, 10, 10), -1)

        # Sleek Chassis Body (Crimson Metallic Red)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (40, 40, 200), -1)
        cv2.rectangle(frame, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (25, 25, 130), 2)

        # Side Mirrors
        mirror_y = (y1 + int(h * 0.28)) if facing_down else (y2 - int(h * 0.28))
        cv2.rectangle(frame, (x1 - 2, mirror_y - 2), (x1 + 3, mirror_y + 2), (40, 40, 200), -1)
        cv2.rectangle(frame, (x2 - 3, mirror_y - 2), (x2 + 2, mirror_y + 2), (40, 40, 200), -1)

        # Cabin / Roof panel
        cabin_pad_x = max(6, int(w * 0.16))
        cabin_y1 = (y1 + int(h * 0.22)) if facing_down else (y1 + int(h * 0.35))
        cabin_y2 = (y2 - int(h * 0.35)) if facing_down else (y2 - int(h * 0.22))
        cv2.rectangle(frame, (x1 + cabin_pad_x, min(cabin_y1, cabin_y2)),
                      (x2 - cabin_pad_x, max(cabin_y1, cabin_y2)), (60, 60, 220), -1)

        # Front Windshield (Curved dark glass)
        ws_y1 = (y1 + int(h * 0.20)) if facing_down else (y2 - int(h * 0.32))
        ws_y2 = (y1 + int(h * 0.32)) if facing_down else (y2 - int(h * 0.20))
        cv2.rectangle(frame, (x1 + cabin_pad_x, min(ws_y1, ws_y2)), (x2 - cabin_pad_x, max(ws_y1, ws_y2)), (50, 45, 40), -1)

        # Rear Glass
        rg_y1 = (y2 - int(h * 0.30)) if facing_down else (y1 + int(h * 0.22))
        rg_y2 = (y2 - int(h * 0.22)) if facing_down else (y1 + int(h * 0.30))
        cv2.rectangle(frame, (x1 + cabin_pad_x, min(rg_y1, rg_y2)), (x2 - cabin_pad_x, max(rg_y1, rg_y2)), (50, 45, 40), -1)

        # Headlights & Taillights
        if facing_down:
            cv2.circle(frame, (x1 + 6, y1 + 4), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x2 - 6, y1 + 4), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x1 + 6, y2 - 4), 3, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y2 - 4), 3, (0, 0, 255), -1)
        else:
            cv2.circle(frame, (x1 + 6, y2 - 4), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x2 - 6, y2 - 4), 3, (180, 255, 255), -1)
            cv2.circle(frame, (x1 + 6, y1 + 4), 3, (0, 0, 255), -1)
            cv2.circle(frame, (x2 - 6, y1 + 4), 3, (0, 0, 255), -1)
