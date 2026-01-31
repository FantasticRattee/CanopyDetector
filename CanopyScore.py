#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pillow_heif = None


IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate a canopy connectivity score from images by detecting green canopy, "
            "finding connected components, and scoring close + overlapping canopies."
        )
    )
    parser.add_argument(
        "--input",
        default="/Users/rattee/Desktop/SeniorProject/Canopy_2/Test",
        help="Image file or folder containing images",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=640,
        help="Resize frames to this width for speed (default: 640)",
    )
    parser.add_argument(
        "--distance-pct",
        type=float,
        default=0.03,
        help="Distance threshold as fraction of frame width (default: 0.03)",
    )
    parser.add_argument(
        "--distance-px",
        type=int,
        default=None,
        help="Distance threshold in pixels (overrides --distance-pct)",
    )
    parser.add_argument(
        "--overlap-thresh",
        type=float,
        default=0.25,
        help="Minimum overlap ratio between canopy bounding boxes (default: 0.25)",
    )
    parser.add_argument(
        "--min-area-pct",
        type=float,
        default=0.001,
        help="Min canopy component area as fraction of frame (default: 0.001)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=None,
        help="Min canopy component area in pixels (overrides --min-area-pct)",
    )
    parser.add_argument(
        "--debug-dir",
        default=None,
        help="Optional directory to write debug frames",
    )
    return parser.parse_args()


def list_images(path: Path):
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    items = []
    for item in sorted(path.iterdir()):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTS:
            items.append(item)
    return items


def resize_by_width(frame, width):
    if width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w == width:
        return frame
    scale = width / float(w)
    new_h = int(round(h * scale))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def branch_mask(frame):
    # 1. Split Channels (BGR)
    b, g, r = cv2.split(frame)
    # Convert to Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Sky Filtering:
    # Sky is often characterized by High Blue channel OR High Luminance.
    # Analyzing 'sky.jpg', Blue mean is 227, Gray mean is 168.
    # Analyzing '1.jpg' (branches), Blue mean is 76, Gray mean is 83.
    # New strict threshold:
    # - Pixel is SKY if Blue > 140 OR Gray > 140
    # This assumes branches are significantly darker silouettes.
    # Using bitwise OR for masking
    _, mask_b = cv2.threshold(b, 140, 255, cv2.THRESH_BINARY)
    _, mask_g = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
    sky_mask = cv2.bitwise_or(mask_b, mask_g)
    
    # 2. Enhance Contrast (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 3. Blur slightly
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    # 4. Adaptive Thresholding
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # Apply Sky Mask: hard set sky pixels to 0 (black)
    thresh[sky_mask == 255] = 0

    # 5. Morphological Operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    erosion = cv2.erode(thresh, kernel, iterations=1)
    
    # Dilate to connect segments
    kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(erosion, kernel_connect, iterations=1)
    
    return mask


def load_image(path: Path):
    if Image is None:
        raise RuntimeError(
            "PIL is not available. Install with: python -m pip install pillow pillow-heif"
        )
    if path.suffix.lower() in {".heic", ".heif"} and pillow_heif is None:
        raise RuntimeError(
            "HEIC support requires pillow-heif. Install with: python -m pip install pillow-heif"
        )
    image = Image.open(path)
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def compute_components(mask, min_area):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        components.append(
            {
                "label": label,
                "area": int(area),
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
            }
        )
    return components


def bbox_distance(a, b):
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]

    dx = max(ax1 - bx2, bx1 - ax2, 0)
    dy = max(ay1 - by2, by1 - ay2, 0)
    return math.hypot(dx, dy)


def overlap_ratio(a, b):
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]

    overlap_x = max(0, min(ax2, bx2) - max(ax1, bx1))
    overlap_y = max(0, min(ay2, by2) - max(ay1, by1))
    if overlap_x == 0 and overlap_y == 0:
        return 0.0
    overlap_x_ratio = overlap_x / max(1, min(a["w"], b["w"]))
    overlap_y_ratio = overlap_y / max(1, min(a["h"], b["h"]))
    return max(overlap_x_ratio, overlap_y_ratio)


def find_clusters(components, distance_px):
    # Build adjacency
    n = len(components)
    adj = [[] for _ in range(n)]
    
    # This is O(N^2), but N (number of components) is usually small (< few hundreds)
    # independent of image size.
    edges = []
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = bbox_distance(components[i], components[j])
            if dist <= distance_px:
                adj[i].append(j)
                adj[j].append(i)
                edges.append((i, j))
                
    # Find connected components (clusters) using BFS
    visited = [False] * n
    clusters = []
    
    for i in range(n):
        if not visited[i]:
            # Start new cluster
            cluster_indices = []
            queue = [i]
            visited[i] = True
            while queue:
                curr = queue.pop(0)
                cluster_indices.append(curr)
                for neighbor in adj[curr]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            clusters.append(cluster_indices)
            
    return clusters, edges


def frame_score(frame, args):
    frame = resize_by_width(frame, args.resize_width)
    mask = branch_mask(frame)
    frame_area = mask.shape[0] * mask.shape[1]
    
    # Calculate raw coverage first
    canopy_area = cv2.countNonZero(mask)
    coverage = canopy_area / float(frame_area) if frame_area else 0.0

    if args.min_area is None:
        min_area = max(1, int(round(frame_area * args.min_area_pct)))
    else:
        min_area = max(1, int(args.min_area))

    components = compute_components(mask, min_area)
    
    if args.distance_px is None:
        distance_px = max(1, int(round(args.resize_width * args.distance_pct)))
    else:
        distance_px = max(1, int(args.distance_px))

    clusters, connections = find_clusters(components, distance_px)
    
    # Score is the area of the LARGEST connected cluster relative to frame size
    max_cluster_area = 0
    largest_cluster_idx = -1
    
    # Track bridging properties of the largest cluster
    best_span_ratio = 0.0
    best_is_bridge = False
    
    frame_width = frame.shape[1]

    for idx, cluster_indices in enumerate(clusters):
        # Calculate Area
        c_area = sum(components[i]["area"] for i in cluster_indices)
        
        # Calculate Span (Bridging)
        c_min_x = frame_width
        c_max_x = 0
        for i in cluster_indices:
            comp = components[i]
            # Left edge of component
            c_min_x = min(c_min_x, comp["x"])
            # Right edge of component
            c_max_x = max(c_max_x, comp["x"] + comp["w"])
            
        span_width = max(0, c_max_x - c_min_x)
        span_ratio = span_width / float(frame_width) if frame_width else 0.0
        
        # Check if it bridges (Strict Left-to-Right Crossing)
        # Must start at left (< 10%) and end at right (> 90%)
        starts_left = (c_min_x < frame_width * 0.10)
        ends_right = (c_max_x > frame_width * 0.90)
        
        is_bridge = (starts_left and ends_right)

        # We select the "Best" cluster primarily by Area, 
        # but we could also select by "Is Bridge". 
        # Let's stick to Largest Green Cluster, then measure its bridging.
        if c_area > max_cluster_area:
            max_cluster_area = c_area
            largest_cluster_idx = idx
            best_span_ratio = span_ratio
            best_is_bridge = is_bridge
            
    # New Score Definition
    # Base: How much of the image is the main cluster?
    cluster_coverage = max_cluster_area / float(frame_area) if frame_area else 0.0
    
    # Weight: Penalize if it doesn't cross the screen.
    # If span is 0.5 (halfway), score drops to 0.25x.
    span_weight = best_span_ratio ** 2
    
    # Bonus: If it is a confirmed bridge, give it a validity boost.
    bridge_bonus = 1.2 if best_is_bridge else 1.0
    
    score = cluster_coverage * span_weight * bridge_bonus
    
    # Mark the components in the largest cluster for debug
    if largest_cluster_idx >= 0:
        main_cluster_set = set(clusters[largest_cluster_idx])
        for i, comp in enumerate(components):
            comp["is_main"] = (i in main_cluster_set)
    else:
        for comp in components:
            comp["is_main"] = False

    # Return structure
    clustering_efficiency = max_cluster_area / float(canopy_area) if canopy_area else 0.0
    
    return score, coverage, clustering_efficiency, best_is_bridge, components, connections, frame, mask


def draw_debug(frame, mask, components, connections):
    debug = frame.copy()
    # Draw faint mask
    # debug[mask > 0] = (0, 100, 0)
    
    # Draw connections first
    for i, j in connections:
        a = components[i]
        b = components[j]
        ax = a["x"] + a["w"] // 2
        ay = a["y"] + a["h"] // 2
        bx = b["x"] + b["w"] // 2
        by = b["y"] + b["h"] // 2
        cv2.line(debug, (ax, ay), (bx, by), (0, 255, 255), 1)

    # Draw components
    for comp in components:
        x, y, w, h = comp["x"], comp["y"], comp["w"], comp["h"]
        # Main cluster = Green, Others = Red
        color = (0, 255, 0) if comp.get("is_main") else (0, 0, 255)
        thickness = 2 if comp.get("is_main") else 1
        cv2.rectangle(debug, (x, y), (x + w, y + h), color, thickness)
        
    return debug


def analyze_image(path: Path, args):
    try:
        frame = load_image(path)
    except Exception as exc:
        print(f"{path.name}\tERROR: {exc}")
        return None

    (
        score,
        coverage,
        connectivity_ratio,
        is_bridge,
        components,
        connections,
        resized_frame,
        mask,
    ) = frame_score(frame, args)

    if args.debug_dir:
        debug_dir = Path(args.debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug = draw_debug(resized_frame, mask, components, connections)
        out_path = debug_dir / f"{path.stem}_debug.jpg"
        cv2.imwrite(str(out_path), debug)

    return {
        "image": path.name,
        "frames": 1,
        "score": score,
        "coverage": coverage,
        "connectivity": connectivity_ratio,
        "bridge": is_bridge,
    }


def main():
    args = parse_args()
    input_dir = Path(args.input)
    items = list_images(input_dir)
    if not items:
        print(f"No images found in {input_dir}")
        return 1

    results = []
    for item in items:
        result = analyze_image(item, args)
        if result:
            results.append(result)
            print(
                f"{result['image']}\tframes={result['frames']}\t"
                f"bridge={'YES' if result['bridge'] else 'NO'}\t"
                f"coverage={result['coverage']:.3f}\t"
                f"connectivity={result['connectivity']:.3f}\t"
                f"score={result['score']:.3f}\n"
            )

    if results:
        overall = sum(r["score"] for r in results) / len(results)
        print(f"AVERAGE\timages={len(results)}\tscore={overall:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
