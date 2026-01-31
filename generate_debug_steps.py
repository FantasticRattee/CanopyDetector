import cv2
import numpy as np
from pathlib import Path

# Load settings from main script logic
def generate_steps(image_path, output_dir):
    path = Path(image_path)
    if not path.exists():
        print(f"Error: {path} not found")
        return

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    frame = cv2.imread(str(path))
    if frame is None:
        print("Error loading image")
        return

    # Resize for consistent viewing
    width = 640
    h, w = frame.shape[:2]
    scale = width / float(w)
    new_h = int(round(h * scale))
    frame = cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)

    # Save Step 0: Original
    cv2.imwrite(str(out / "step0_original.jpg"), frame)

    # Step 1: Sky Filtering
    b, g, r = cv2.split(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    _, mask_b = cv2.threshold(b, 140, 255, cv2.THRESH_BINARY)
    _, mask_g = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
    sky_mask = cv2.bitwise_or(mask_b, mask_g)
    
    # Visualizing Sky Mask (White = Sky, Black = Not Sky)
    cv2.imwrite(str(out / "step1_sky_mask.jpg"), sky_mask)

    # Step 2: Adaptive Thresholding
    # Enhance
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    # Thresh
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    cv2.imwrite(str(out / "step2_raw_threshold.jpg"), thresh)

    # Apply Sky Mask
    thresh_masked = thresh.copy()
    thresh_masked[sky_mask == 255] = 0
    cv2.imwrite(str(out / "step2_threshold_masked.jpg"), thresh_masked)

    # Step 3: Morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    erosion = cv2.erode(thresh, kernel, iterations=1) # Note: using unmasked for demo comparison or masked? Let's use masked
    # Actually, logic applies mask after threshold.
    erosion = cv2.erode(thresh_masked, kernel, iterations=1)
    
    kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    morph_final = cv2.dilate(erosion, kernel_connect, iterations=1)
    
    cv2.imwrite(str(out / "step3_morphology.jpg"), morph_final)

    # Step 4: Grouping (Visualized)
    # Re-use existing debug logic simplified
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(morph_final, connectivity=8)
    
    # Draw boxes
    debug_viz = frame.copy()
    frame_width = frame.shape[1]
    
    for label in range(1, num):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]
        
        if area < 50: continue # ignore tiny

        # Check bridge
        c_min_x = x
        c_max_x = x + w
        starts_left = (c_min_x < frame_width * 0.10)
        ends_right = (c_max_x > frame_width * 0.90)
        is_bridge = starts_left and ends_right
        
        color = (0, 255, 0) if is_bridge else (0, 0, 255) # Green if bridge, Red if not
        thick = 2 if is_bridge else 1
        cv2.rectangle(debug_viz, (x, y), (x+w, y+h), color, thick)
        
        if is_bridge:
             cv2.putText(debug_viz, "BRIDGE", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imwrite(str(out / "step4_final_grouping.jpg"), debug_viz)
    print("Steps generated in", out)

generate_steps(
    "/Users/rattee/Desktop/SeniorProject/Canopy_2/Test/1.jpg", 
    "/Users/rattee/.gemini/antigravity/brain/bdf592c5-abfe-4310-a1ac-7d9e87a9262d/visuals"
)
