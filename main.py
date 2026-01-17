# ============================================================
# OBJECT COUNTING USING YOLO + ROI + LINE CROSSING
# WITH CENTER SMOOTHING (SIMPLE VERSION)
# ============================================================


# ----------------------------
# STEP 1 : IMPORT LIBRARIES
# ----------------------------
from ultralytics import YOLO              # YOLO object detection & tracking
import cv2                                # OpenCV for video handling & drawing
import numpy as np                        # Numerical computationsQ
from collections import defaultdict, deque  # Memory structures for tracking


# ----------------------------
# STEP 2 : LOAD YOLO MODEL & VIDEO
# ----------------------------
model = YOLO("yolo11x.pt")                # Load YOLO model weights
cap = cv2.VideoCapture("input.mp4")       # Load input video

fps = int(cap.get(cv2.CAP_PROP_FPS))

# ----------------------------
# VIDEO WRITER
# ----------------------------
fourcc = cv2.VideoWriter_fourcc(*"MP4v")
out = cv2.VideoWriter(
    "output.mp4",
    fourcc,
    30,
    (1280,720)
)



# ---------------------------------------------------------
# STEP 3 : MEMORY FOR CENTER SMOOTHING
# ---------------------------------------------------------
# Stores last 10 center points for each tracked object
center_history = defaultdict(lambda: deque(maxlen=10))

# Stores previous center for line-crossing comparison
previous_centers = {}  

# ---------------------------------------------------------
# STEP 4 : CENTER SMOOTHING FUNCTION
# ---------------------------------------------------------
def get_smooth_center(track_id, new_center):

    # Add current center to history
    center_history[track_id].append(new_center)

    # Separate X and Y coordinates
    xs = [c[0] for c in center_history[track_id]]
    ys = [c[1] for c in center_history[track_id]]

    # Compute average X and Y
    avg_x = int(sum(xs) / len(xs))
    avg_y = int(sum(ys) / len(ys))

    # Return smoothed center
    return (avg_x, avg_y)


# ---------------------------------------------------------
# STEP 5 : LINE CROSSING FUNCTION
# ---------------------------------------------------------
def is_center_crossing_line(prev_center, curr_center, line_p1, line_p2):

    x1, y1 = line_p1
    x2, y2 = line_p2

    px, py = prev_center
    cx, cy = curr_center

    # Determine which side of the line the points lie on
    prev_side = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    curr_side = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)

    # If sign changes → crossing detected
    return prev_side * curr_side < 0


# ---------------------------------------------------------
# STEP 6 : ROI & LINE DRAWING FUNCTIONS
# ---------------------------------------------------------
def draw_roi(frame, points, color):
    # Create a copy of the original frame
    # This is done so we can draw on the copy (overlay)
    # without permanently modifying the original frame
    overlay = frame.copy()

    # Fill the polygon defined by 'points' on the overlay image
    # np.array(points, np.int32) converts the list of points
    # into the format required by OpenCV
    # The polygon is filled with the given color
    cv2.fillPoly(overlay, [np.array(points, np.int32)], color)

    # Blend the overlay with the original frame
    # 0.25 → transparency of the overlay (ROI color)
    # 0.75 → transparency of the original frame
    # 0    → gamma value (brightness adjustment)
    # This creates a semi-transparent ROI effect
    return cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)


def draw_line(frame, line_points):
    cv2.line(frame, line_points[0], line_points[1], (0, 0, 255), 4)
    return frame


# ---------------------------------------------------------
# STEP 7 : COUNTING MEMORY
# ---------------------------------------------------------
# It stores ONLY unique values (no duplicate IDs allowed)
# Example:
# counted_down_ids = {3, 7, 12}
# If track_id = 7 comes again → already counted → skip counting
counted_down_ids = set()
counted_up_ids = set()


# ---------------------------------------------------------
# STEP 8 : PROCESS DETECTIONS & COUNTING
# ---------------------------------------------------------
def process_detections(frame, results,
                       down_roi, up_roi,
                       down_line, up_line,
                       down_count, up_count):

    for box in results.boxes:

        # Skip detections without tracking ID
        if box.id is None:
            continue

        track_id = int(box.id)

        # Bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Compute raw center
        raw_center = ((x1 + x2) // 2, (y1 + y2) // 2)

        # Smooth center
        smooth_center = get_smooth_center(track_id, raw_center)

        # Check ROI membership
        in_down_roi = cv2.pointPolygonTest(
            np.array(down_roi, np.int32), smooth_center, False
        ) >= 0

        in_up_roi = cv2.pointPolygonTest(
            np.array(up_roi, np.int32), smooth_center, False
        ) >= 0

        # ----------------------------
        # DOWN COUNT
        # ----------------------------
        # Check if the object is inside the DOWN ROI
        # AND ensure this object has NOT been counted before in DOWN direction
        if in_down_roi and track_id not in counted_down_ids:

            # Check if this object existed in the previous frame
            # (needed to compare movement across frames)
            if track_id in previous_centers:

                # Check whether the object’s center crossed the DOWN counting line
                # between the previous frame and the current frame
                if is_center_crossing_line(
                    previous_centers[track_id],  # center position in previous frame
                    smooth_center,               # center position in current frame
                    down_line[0],                # starting point of DOWN line
                    down_line[1]                 # ending point of DOWN line
                ):

                    # Increment the DOWN counter by 1
                    # because a valid line crossing is detected
                    down_count += 1

                    # Add this track_id to the counted_down_ids set
                    # to ensure the same object is NOT counted again
                    counted_down_ids.add(track_id)


        # ----------------------------
        # UP COUNT
        # ----------------------------
        if in_up_roi and track_id not in counted_up_ids:
            if track_id in previous_centers:
                if is_center_crossing_line(
                    previous_centers[track_id],
                    smooth_center,
                    up_line[0], up_line[1]
                ):
                    up_count += 1
                    counted_up_ids.add(track_id)

        # Update previous center
        previous_centers[track_id] = smooth_center

        # Draw visuals
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.circle(frame, smooth_center, 5, (0, 255, 0), -1)
        cv2.putText(frame, f"ID:{track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 0), 2)

    return frame, down_count, up_count


# ---------------------------------------------------------
# STEP 9 : DEFINE ROIs & COUNTING LINES
# ---------------------------------------------------------
down_roi_points = [(1082, 0), (1280, 0), (1280, 133), (410, 720), (0, 720)]
up_roi_points   = [(1280, 133), (410, 720), (1280, 720)]

down_line_points = [(523, 370), (650, 556)]
up_line_points   = [(1032, 300), (1173, 553)]


# ---------------------------------------------------------
# STEP 10 : INITIALIZE COUNTERS
# ---------------------------------------------------------
down_count = 0
up_count = 0


# ============================================================
# STEP 11 : MAIN VIDEO LOOP
# ============================================================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    # Draw ROIs
    frame = draw_roi(frame, down_roi_points, (255, 0, 0))
    frame = draw_roi(frame, up_roi_points, (0, 255, 0))

    # Draw counting lines
    frame = draw_line(frame, down_line_points)
    frame = draw_line(frame, up_line_points)

    # YOLO detection + tracking
    results = model.track(
        frame,
        persist=True,       # Maintain consistent IDs
        verbose=False,      # Disable logs
        classes=[0]         # Detect only persons
    )[0]

    # Process detections
    frame, down_count, up_count = process_detections(
        frame, results,
        down_roi_points, up_roi_points,
        down_line_points, up_line_points,
        down_count, up_count
    )

    # ---------------------------------------------------------
    # STEP 12 : DISPLAY COUNTS
    # ---------------------------------------------------------
    cv2.rectangle(frame, (5, 5), (220, 55), (0, 255, 255), -1)
    cv2.putText(frame, f"DOWN : {down_count}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 0, 0), 4)

    cv2.rectangle(frame, (5, 60), (220, 110), (0, 255, 255), -1)
    cv2.putText(frame, f"UP : {up_count}",
                (10, 95), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 0, 0), 4)

    cv2.imshow("Object Counter", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# STEP 13 : CLEANUP
# ============================================================
cap.release()
cv2.destroyAllWindows()
