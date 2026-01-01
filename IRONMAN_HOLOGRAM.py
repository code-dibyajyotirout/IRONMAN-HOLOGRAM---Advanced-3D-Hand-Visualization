"""

IRONMAN HOLOGRAM - Advanced 3D Hand Visualization


An advanced versionB with:
- DETACH MODE: Pull out individual finger segments
- ZOOM/PAN: Use pinch distance to zoom, cursor to move
- SNAP BACK: Put pieces back into place

THREE MODES:
1. AR: Live hand tracking overlay
2. 360_VIEW: Hover over segments, pinch to detach
3. 360_DETACHED: Move/zoom detached part, snap it back

CONTROLS:
- SPACE: Cycle modes (AR → 360_VIEW → AR)
- PINCH: Detach hovered segment / Snap back
- MOVE HAND: Rotates detached piece in 3D
- SPREAD FINGERS: Zoom in on detached piece

CONCEPTS:
- Cross Product: Finding perpendicular directions in 3D
- Rotation Matrices: Rotating objects around X/Y/Z axes
- Normal Vectors: Direction pointing "out" of a surface
- Real-time Hand Pose Rotation: Matching virtual object to hand orientation


"""
# LIBRARY IMPORTS
import cv2              # OpenCV: The library used to access the webcam and draw images.
import mediapipe as mp  # MediaPipe: Google's AI library that tracks your hand landmarks.
import numpy as np      # NumPy: A math library for handling lists of numbers (arrays) and 3D math.
import time             # Time: Used to track how long the app has been running (for animation).
import math             # Math: Basic math functions like sine, cosine, and square root.

# CONFIGURATION SETTINGS
CAMERA_INDEX = 0
        # Try 0 if your camera doesn't open
WINDOW_NAME = "IRON-MAN HOLOGRAM"
BG_COLOR = (0, 0, 0)    # Black Background

# --- Theme Colors (Blue/Cyan/Sci-Fi) ---
# Format is (Blue, Green, Red),opencv take input in (b,g,r) format
DOT_COLOR_1 = (255, 0, 0)         # Pure Blue
DOT_COLOR_2 = (255, 255, 0)       # Cyan
WIRE_COLOR = (200, 200, 200)      # Silver (Default lines)
HIGHLIGHT_COLOR = (0, 255, 255)   # Yellow (When you hover over a part)
SNAP_COLOR = (0, 0, 255)          # Red (When you pinch/click)
CURSOR_COLOR = (0, 255, 0)        # Green (The virtual mouse cursor)
SLOT_COLOR = (0, 255, 0)          # Green (The target where a piece snaps back in)

class CyberGloveApp:
    def __init__(self):
        """
        SETUP FUNCTION: Runs once when the app starts.
        """
        # 1. Initialize Camera
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0) # Fallback to default camera,needed if you are using web cam instead of normal pc normal cam which is usually at index 0

        # 2. Initialize AI Hand Tracker
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,              # Only track one hand
            min_detection_confidence=0.7, # 70% confidence required
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        
        # 3. App State Variables
        self.start_time = time.time()
        self.mode = "AR"                  # Start in AR mode
        
        self.detached_part = None         # Stores which finger part is "pulled out"
        self.zoom_level = 1.0
        
        # Pinch (Click) Logic
        self.last_pinch_time = 0
        self.pinch_cooldown = 0.5         # Seconds to wait between clicks

    def get_perpendicular_vectors(self, v):
        """
        MATH HELPER: Finds directions 'Up' and 'Right' relative to a finger bone
        so we can draw a ring around it.
        """
        v = v / (np.linalg.norm(v) + 1e-9) # Normalize (make length 1)
        if abs(v[0]) < 0.9: a = np.array([1, 0, 0])
        else: a = np.array([0, 1, 0])
        u = np.cross(v, a)
        u = u / (np.linalg.norm(u) + 1e-9)
        w = np.cross(v, u)
        return u, w

    def get_hand_rotation(self, landmarks_np):
        """
        MATH HELPER (NEW): 
        Calculates how your REAL hand is rotated in 3D space.
        We use this to rotate the "Detached" virtual parts.
        """
        # We use 3 points to define a plane: Wrist, Index knuckle, Pinky knuckle
        p0 = landmarks_np[0]   # Wrist
        p5 = landmarks_np[5]   # Index
        p17 = landmarks_np[17] # Pinky
        
        v1 = p5 - p0  # Vector pointing up the hand
        v2 = p17 - p0 # Vector pointing to the side
        
        v1 = v1 / (np.linalg.norm(v1) + 1e-9)
        v2 = v2 / (np.linalg.norm(v2) + 1e-9)
        
        # Cross product gives a vector pointing OUT of your palm (Normal)
        normal = np.cross(v1, v2)
        normal = normal / (np.linalg.norm(normal) + 1e-9)
        
        # Build the Rotation Matrix (X, Y, Z axes)
        y_axis = v1
        z_axis = normal
        x_axis = np.cross(y_axis, z_axis)
        
        rot_mat = np.column_stack((x_axis, y_axis, z_axis))
        return rot_mat

    def generate_rings(self, p1, p2, num_rings=4, points_per_ring=8, radius=0.02, phase_shift=0, time_offset=0):
        """
        GEOMETRY GENERATOR: Creates the 3D points for the sci-fi rings.
        """
        v = p2 - p1
        u, w = self.get_perpendicular_vectors(v)
        rings = []
        rotation_speed = 0.5 
        
        for i in range(num_rings):
            alpha = (i + 1) / (num_rings + 1)
            center = p1 + v * alpha
            current_radius = radius * (1.0 - 0.1 * abs(0.5 - alpha))
            
            ring_points = []
            angle_offset = time_offset * rotation_speed + phase_shift 
            
            for j in range(points_per_ring):
                angle = (j / points_per_ring) * 2 * np.pi + angle_offset
                pt = center + current_radius * (math.cos(angle) * u + math.sin(angle) * w)
                ring_points.append(pt)
            rings.append(ring_points)
        return rings

    def project_point(self, pt3d, w, h, scale=1.0, offset=(0,0)):
        """
        RENDERER: Converts a 3D point (X,Y,Z) -> 2D Pixel (X,Y)
        """
        x = int(pt3d[0] * w * scale + offset[0])
        y = int(pt3d[1] * h * scale + offset[1])
        return (x, y)

    def draw_glove(self, canvas, landmarks_np, w, h, mode="AR", cursor_pos=None, is_pinching=False, pinch_dist=0, live_rot=None):
        """
        MAIN DRAWING FUNCTION:
        Handles the complex logic of where to draw every line and dot.
        """
        fingers = [
            [0, 1, 2, 3, 4],       # Thumb
            [0, 5, 6, 7, 8],       # Index
            [0, 9, 10, 11, 12],    # Middle
            [0, 13, 14, 15, 16],   # Ring
            [0, 17, 18, 19, 20]    # Pinky
        ]
        
        t = time.time() - self.start_time
        
        # --- 1. CALCULATE SCALES & TRANSFORMS ---
        # "Base" is the main body of the hand (centered in screen for 360 mode)
        min_vals = np.min(landmarks_np, axis=0)
        max_vals = np.max(landmarks_np, axis=0)
        max_dim = np.max(max_vals - min_vals)
        
        base_scale = 1.0
        base_offset = (0, 0)
        
        if mode != "AR":
            if max_dim > 0: base_scale = 0.5 / max_dim
            base_offset = (w//2, h//2)
            
        # "Detached" transform is for the piece you pulled out
        det_scale = base_scale
        det_offset = base_offset
        
        if mode == "360_DETACHED":
            # Zoom logic: Spread fingers = Zoom In
            zoom_factor = max(0.5, min(8.0, pinch_dist * 40)) 
            det_scale = zoom_factor * 2.0 
            
            # Pan logic: The part follows your virtual cursor
            if cursor_pos:
                det_offset = cursor_pos
            else:
                det_offset = (w//2, h//2)

        # --- 2. HOVER DETECTION (Finding which part to select) ---
        hovered_part = None
        if mode == "360_VIEW" and cursor_pos is not None:
            min_dist = 1000
            for f_idx, finger in enumerate(fingers):
                for i in range(len(finger) - 1):
                    # Check distance from cursor to bone center
                    idx1, idx2 = finger[i], finger[i+1]
                    p1 = landmarks_np[idx1]
                    p2 = landmarks_np[idx2]
                    seg_center_3d = (p1 + p2) / 2
                    seg_center_2d = self.project_point(seg_center_3d, w, h, base_scale, base_offset)
                    dist = math.hypot(cursor_pos[0] - seg_center_2d[0], cursor_pos[1] - seg_center_2d[1])
                    if dist < 40 and dist < min_dist:
                        min_dist = dist
                        hovered_part = (f_idx, i)

        # --- 3. SNAP LOGIC (Putting the part back) ---
        snap_ready = False
        # If we are holding a part AND have a cursor...
        if mode == "360_DETACHED" and self.detached_part and cursor_pos:
            f_idx, i = self.detached_part
            finger = fingers[f_idx]
            idx1, idx2 = finger[i], finger[i+1]
            p1 = landmarks_np[idx1]
            p2 = landmarks_np[idx2]
            
            # Calculate where the "Slot" is on the main body
            slot_center_3d = (p1 + p2) / 2
            slot_center_2d = self.project_point(slot_center_3d, w, h, base_scale, base_offset)
            
            # Is the detached part close to its original slot?
            dist_to_slot = math.hypot(cursor_pos[0] - slot_center_2d[0], cursor_pos[1] - slot_center_2d[1])
            
            if dist_to_slot < 50: # Snap Threshold (50 pixels)
                snap_ready = True
                cv2.circle(canvas, slot_center_2d, 15, SLOT_COLOR, 2) # Draw Target Circle
                
                # If user lets go (stops pinching) -> SNAP!
                if not is_pinching: 
                    self.detached_part = None  # Clear selection
                    self.mode = "360_VIEW"     # Go back to view mode
                    return # Exit function to refresh screen

        # --- 4. DRAWING LOOP (Iterate every finger bone) ---
        for f_idx, finger in enumerate(fingers):
            n_rings = 3
            pts_ring = 6
            prev_segment_last_ring = None 

            for i in range(len(finger) - 1):
                # Is this specific bone the one we detached?
                is_detached = (self.detached_part == (f_idx, i))
                
                current_scale = base_scale
                current_offset = base_offset
                
                idx1, idx2 = finger[i], finger[i+1]
                p1 = landmarks_np[idx1]
                p2 = landmarks_np[idx2]
                
                # --- APPLY ROTATION ---
                # Case A: Detached Part -> Rotates with your Real Hand (live_rot)
                if mode == "360_DETACHED" and is_detached and live_rot is not None:
                    seg_center = (p1 + p2) / 2
                    # Rotate around its own center
                    p1_rot = np.dot(p1 - seg_center, live_rot) 
                    p2_rot = np.dot(p2 - seg_center, live_rot)
                    p1_final = p1_rot
                    p2_final = p2_rot
                    current_scale = det_scale
                    current_offset = det_offset
                # Case B: Body -> Rotates automatically or stays static
                else:
                    p1_final = p1
                    p2_final = p2
                
                # Generate Rings
                radius = 0.025 if i > 0 else 0.035
                if mode != "AR": radius = 0.015 if i > 0 else 0.02 
                rings = self.generate_rings(p1_final, p2_final, num_rings=n_rings, points_per_ring=pts_ring, radius=radius, phase_shift=0, time_offset=t)
                
                # Color Logic
                is_hovered = (hovered_part == (f_idx, i))
                wire_col = WIRE_COLOR
                if is_hovered: wire_col = HIGHLIGHT_COLOR
                if is_detached and snap_ready: wire_col = SLOT_COLOR # Turn Green if ready to snap
                
                # Logic: If clicked, Detach this part
                if mode == "360_VIEW" and is_hovered and is_pinching:
                    if time.time() - self.last_pinch_time > self.pinch_cooldown:
                        self.detached_part = (f_idx, i)
                        self.mode = "360_DETACHED"
                        self.last_pinch_time = time.time()
                        return 

                # Draw the actual lines
                for r_idx, ring in enumerate(rings):
                    color = DOT_COLOR_1 if r_idx % 2 == 0 else DOT_COLOR_2
                    if is_hovered: color = HIGHLIGHT_COLOR
                    if is_detached and snap_ready: color = SLOT_COLOR
                    
                    # If looking at detached part, dim the rest of the body so it fades back
                    if mode == "360_DETACHED" and not is_detached:
                        color = tuple([c//3 for c in color])      # Divide color by 3 to darken
                        wire_col_dim = tuple([c//3 for c in wire_col])
                    else:
                        wire_col_dim = wire_col

                    pts_2d = []
                    for pt_3d in ring:
                        pt_2d = self.project_point(pt_3d, w, h, current_scale, current_offset)
                        pts_2d.append(pt_2d)
                    
                    pts_np = np.array(pts_2d, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [pts_np], True, wire_col_dim, 1)
                    
                    # Connect rings with lines
                    if r_idx > 0:
                        prev_ring = rings[r_idx-1]
                        for k in range(len(ring)):
                            pt_curr = self.project_point(ring[k], w, h, current_scale, current_offset)
                            pt_prev = self.project_point(prev_ring[k], w, h, current_scale, current_offset)
                            cv2.line(canvas, pt_curr, pt_prev, wire_col_dim, 1)
                    
                    # Connect segments together (unless detached)
                    if r_idx == 0 and prev_segment_last_ring is not None:
                         prev_is_detached = (self.detached_part == (f_idx, i-1))
                         if not is_detached and not prev_is_detached:
                             for k in range(len(ring)):
                                pt_curr = self.project_point(ring[k], w, h, current_scale, current_offset)
                                pt_prev = self.project_point(prev_segment_last_ring[k], w, h, current_scale, current_offset)
                                cv2.line(canvas, pt_curr, pt_prev, wire_col_dim, 1)

                    # Draw Fingertip Cap
                    if i == len(finger) - 2 and r_idx == len(rings) - 1:
                        cv2.fillPoly(canvas, [pts_np], DOT_COLOR_2 if not (mode=="360_DETACHED" and not is_detached) else (80, 80, 0))

                    # Draw Vertices (Dots)
                    for pt in pts_2d:
                        cv2.circle(canvas, pt, 2, color, -1)
                
                prev_segment_last_ring = rings[-1]

    def run(self):
        """
        GAME LOOP: Runs 60 times a second.
        """
        latest_world_landmarks = None
        captured_landmarks = None

        while self.cap.isOpened():
            # 1. Capture Frame
            ret, frame = self.cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1) # Mirror image
            h, w, _ = frame.shape
            
            # 2. Setup Background
            if self.mode == "AR":
                canvas = frame.copy()
            else:
                canvas = (frame * 0.3).astype(np.uint8) # Darken background
                status_text = "HOVER & PINCH TO DETACH" if self.mode == "360_VIEW" else "MOVE & ROTATE"
                cv2.putText(canvas, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # 3. MediaPipe Processing
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)
            
            # 4. Interaction Variables
            cursor_pos = None
            is_pinching = False
            pinch_dist = 0
            live_rot = None
            
            # 5. Process Hand Data
            if results.multi_hand_landmarks:
                live_hand_lm = results.multi_hand_landmarks[0]
                live_lm_np = np.array([[lm.x, lm.y, lm.z] for lm in live_hand_lm.landmark])
                
                # Calculate Cursor (Center of Thumb + Index)
                p4 = live_lm_np[4]
                p8 = live_lm_np[8]
                cx = int((p4[0] + p8[0]) / 2 * w)
                cy = int((p4[1] + p8[1]) / 2 * h)
                cursor_pos = (cx, cy)
                
                # Calculate Pinch
                pinch_dist = np.linalg.norm(p4 - p8)
                
                # If in Detached mode, calculate rotation of REAL hand
                if self.mode == "360_DETACHED":
                    live_rot = self.get_hand_rotation(live_lm_np)
                
                if pinch_dist < 0.05:
                    is_pinching = True
                    cv2.circle(canvas, cursor_pos, 10, SNAP_COLOR, 2)
                else:
                    cv2.circle(canvas, cursor_pos, 5, CURSOR_COLOR, 2)

            if results.multi_hand_world_landmarks:
                latest_world_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in results.multi_hand_world_landmarks[0].landmark])

            # 6. Mode Logic
            if self.mode == "AR":
                if results.multi_hand_landmarks:
                    landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in results.multi_hand_landmarks[0].landmark])
                    self.draw_glove(canvas, landmarks_np, w, h, mode="AR")
            
            elif (self.mode == "360_VIEW" or self.mode == "360_DETACHED") and captured_landmarks is not None:
                # Use Frozen Landmarks
                landmarks_np = captured_landmarks.copy()
                center = np.mean(landmarks_np, axis=0)
                landmarks_np = landmarks_np - center
                
                # Auto-Rotate for the base model
                theta = time.time() * 0.5
                rot_y = np.array([
                    [math.cos(theta), 0, math.sin(theta)],
                    [0, 1, 0],
                    [-math.sin(theta), 0, math.cos(theta)]
                ])
                rot_x = np.array([
                    [1, 0, 0],
                    [0, math.cos(0.3), -math.sin(0.3)],
                    [0, math.sin(0.3), math.cos(0.3)]
                ])
                rotated_landmarks = np.dot(landmarks_np, rot_y)
                rotated_landmarks = np.dot(rotated_landmarks, rot_x)
                
                # Draw Everything
                self.draw_glove(canvas, rotated_landmarks, w, h, 
                                mode=self.mode, 
                                cursor_pos=cursor_pos, 
                                is_pinching=is_pinching,
                                pinch_dist=pinch_dist,
                                live_rot=live_rot) # Pass the real hand rotation!

            # 7. UI Overlays
            cv2.putText(canvas, f"MODE: {self.mode} (SPACE: Reset)", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(WINDOW_NAME, canvas)

            # 8. Inputs
            key = cv2.waitKey(5) & 0xFF
            if key == 27: break
            if key == 32: # SPACE
                if self.mode == "AR":
                    if latest_world_landmarks is not None:
                        captured_landmarks = latest_world_landmarks.copy()
                        self.mode = "360_VIEW"
                    else:
                        print("No hand detected!")
                elif self.mode == "360_VIEW":
                    self.mode = "AR"
                elif self.mode == "360_DETACHED":
                    self.detached_part = None
                    self.mode = "360_VIEW"
            
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1: break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = CyberGloveApp()
    app.run()