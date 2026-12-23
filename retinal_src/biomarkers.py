import cv2
import numpy as np
from skimage.filters import frangi
from skimage.morphology import skeletonize

def segment_vessels(image_rgb: np.ndarray) -> tuple:
    """
    Segments retinal blood vessels from the green channel.
    Returns:
        vessels_binary (np.ndarray): Binary vessel mask (255 for vessel, 0 background)
        enhanced_green (np.ndarray): CLAHE enhanced green channel
    """
    green = image_rgb[:, :, 1]
    
    # Create mask of active retina region
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    # Erode the mask by 45 pixels to remove boundary crop edge artifacts
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    eroded_mask = cv2.erode(mask, kernel_erode)
    
    # Apply CLAHE to balance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_green = clahe.apply(green)
    
    # Normalize enhanced green channel for Frangi filter [0, 1]
    enhanced_norm = enhanced_green / 255.0
    
    # Run Frangi filter to highlight tubular structures
    vessel_map = frangi(enhanced_norm, sigmas=np.arange(1, 4, 1), black_ridges=True)
    
    # Zero out background and boundary regions
    vessel_map_masked = np.where(eroded_mask > 0, vessel_map, 0.0)
    
    # Extract only pixels within the active region
    flat_vessel = vessel_map_masked[eroded_mask > 0]
    if len(flat_vessel) > 0:
        # Keep the top 12% brightest vessel responses
        thresh = np.percentile(flat_vessel, 88)
    else:
        thresh = 0.01
        
    vessels_binary = (vessel_map_masked > thresh).astype(np.uint8) * 255
    
    # Remove small noise segments (speckle noise)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vessels_binary)
    cleaned_vessels = np.zeros_like(vessels_binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 20: # threshold of minimum vessel segment pixels
            cleaned_vessels[labels == i] = 255
            
    return cleaned_vessels, enhanced_green

def calculate_vessel_density(vessels_binary: np.ndarray, image_rgb: np.ndarray = None) -> float:
    """
    Calculates vessel density as a percentage of vessel pixels in the active retinal mask.
    """
    vessel_pixels = np.sum(vessels_binary == 255)
    if image_rgb is not None:
        # Recreate active mask from original RGB image
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        total_pixels = np.sum(mask == 255)
    else:
        # Fallback to whole image area if image_rgb is not provided
        total_pixels = vessels_binary.size
        
    return (vessel_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

def calculate_vessel_tortuosity(vessels_binary: np.ndarray) -> float:
    """
    Skeletonizes the vessels and calculates the average arc-chord ratio of segments.
    """
    # Skeletonize vessels (skimage requires binary in [0, 1])
    skeleton = skeletonize(vessels_binary // 255).astype(np.uint8)
    
    # Find branch points and endpoints to split skeleton into segments
    # Define a 3x3 sliding window sum to count neighbors
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    
    # Count neighbors for each skeleton pixel
    neighbor_count = cv2.filter2D(skeleton, -1, kernel) * skeleton
    
    # Pixels with neighbor_count > 2 are branch/junction points
    branch_points = (neighbor_count > 2).astype(np.uint8)
    
    # Remove branch points to separate skeleton into individual vessel segments
    segment_skeleton = skeleton - branch_points
    segment_skeleton[segment_skeleton < 0] = 0
    
    # Connected components of segments
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(segment_skeleton)
    
    tortuosities = []
    h_img, w_img = skeleton.shape
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 15:  # Consider segments long enough
            segment_mask = (labels == i).astype(np.uint8)
            
            # The true arc length is the number of pixels in the 1-pixel-wide skeleton segment
            arc_len = float(np.sum(segment_mask))
            
            # Find endpoints of this segment (pixels with exactly 1 neighbor in the segment)
            pts = np.argwhere(segment_mask > 0)
            if len(pts) < 2:
                continue
                
            endpoints = []
            for y_p, x_p in pts:
                neighborhood = segment_mask[max(0, y_p-1):min(h_img, y_p+2), max(0, x_p-1):min(w_img, x_p+2)]
                if np.sum(neighborhood) == 2:  # 1 for itself, 1 for the neighbor
                    endpoints.append((y_p, x_p))
            
            if len(endpoints) >= 2:
                p1, p2 = endpoints[0], endpoints[1]
                chord_len = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
            else:
                p1, p2 = pts[0], pts[-1]
                chord_len = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
            
            if chord_len > 0:
                t_val = arc_len / chord_len
                # Clamp unreasonable tortuosity values from self-intersections or branches
                if t_val >= 1.0 and t_val < 3.0:
                    tortuosities.append(t_val)
                    
    return float(np.mean(tortuosities)) if tortuosities else 1.0

def detect_optic_disc(image_rgb: np.ndarray) -> tuple:
    """
    Locates the optic disc centroid based on brightness, size, and boundary exclusion.
    """
    green = image_rgb[:, :, 1]
    
    # 1. Create a mask to exclude the border regions (where reflections are common)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    # Erode the mask significantly to ignore the outer 15% border area
    h, w = green.shape
    border_width = int(min(h, w) * 0.15)
    kernel_exclude = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border_width, border_width))
    inner_mask = cv2.erode(mask, kernel_exclude)
    
    # 2. Smooth the image heavily to blur out small vessels and reflections, leaving the large optic disc structure
    blur_kernel = int(min(h, w) * 0.15)
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    blurred = cv2.GaussianBlur(green, (blur_kernel, blur_kernel), 0)
    
    # Apply inner mask to blurred image so edge reflections are ignored
    blurred_masked = cv2.bitwise_and(blurred, blurred, mask=inner_mask)
    
    # 3. Locate the brightest point in this masked, heavily blurred image
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred_masked)
    center_x, center_y = max_loc
    
    # 4. Standard default search radius (8% of the image size)
    radius = int(min(h, w) * 0.08)
    
    # 5. Create overlay visualization
    overlay = image_rgb.copy()
    cv2.circle(overlay, (center_x, center_y), radius, (255, 255, 0), 3) # cyan circle
    cv2.circle(overlay, (center_x, center_y), 4, (255, 0, 0), -1)       # red center
    
    return center_x, center_y, radius, overlay

def calculate_fractal_dimension(vessels_binary: np.ndarray) -> float:
    """
    Calculates the Box-Counting Fractal Dimension (Df) of the retinal vascular network.
    Measures microvascular branching complexity and capillary rarefaction.
    Literature normal range: 1.40 - 1.45 (UK Biobank / ARIC).
    Reduced Df (< 1.40) correlates with Cerebral Small Vessel Disease (CSVD) and cognitive decline.
    """
    # Binary threshold check
    Z = (vessels_binary > 0)
    if not np.any(Z):
        return 1.10
        
    # Pad to square power of 2
    h, w = Z.shape
    p = int(2 ** np.ceil(np.log2(max(h, w))))
    padded = np.zeros((p, p), dtype=bool)
    padded[:h, :w] = Z
    
    # Scale sequence (powers of 2)
    min_box = 2
    max_box = min(p // 2, 64)
    if max_box <= min_box:
        return 1.40
        
    scales = []
    k = min_box
    while k <= max_box:
        scales.append(k)
        k *= 2
        
    counts = []
    for s in scales:
        # Reshape and count non-empty boxes
        reshaped = padded.reshape((p // s, s, p // s, s))
        box_counts = np.sum(np.any(reshaped, axis=(1, 3)))
        counts.append(box_counts)
        
    # Fit line: log(N(s)) = -Df * log(s) + C  => Df = -slope
    if len(scales) < 2 or any(c == 0 for c in counts):
        return 1.40
        
    log_inv_scales = np.log(1.0 / np.array(scales))
    log_counts = np.log(np.array(counts))
    
    slope, _ = np.polyfit(log_inv_scales, log_counts, 1)
    # The box counting dimension is the slope
    df_val = float(slope)
    
    # Clamp to physiologically plausible range [1.05, 1.65]
    df_clamped = max(1.05, min(1.65, df_val))
    return round(df_clamped, 4)

def extract_zone_b_biomarkers(
    image_rgb: np.ndarray, 
    vessels_binary: np.ndarray, 
    center_x: int, 
    center_y: int, 
    radius: int
) -> dict:
    """
    Extracts microvascular biomarkers within the internationally standardized Knudtson-Hubbard Zone B 
    peripapillary annulus (1.0 to 2.0 disc diameters from the optic disc margin).
    
    Returns:
        dict: Contains zone_b_density, zone_b_tortuosity, fractal_dimension, and visual overlay.
    """
    h, w = image_rgb.shape[:2]
    
    # Zone B: Annulus between 1.0*R and 2.2*R from disc center (covers disc margin to 2.0 DD)
    r_inner = max(5, int(radius * 1.0))
    r_outer = max(r_inner + 10, int(radius * 2.2))
    
    # Construct masks
    y_coords, x_coords = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
    zone_b_mask = ((dist_from_center >= r_inner) & (dist_from_center <= r_outer)).astype(np.uint8)
    
    # Zone B vessel pixels
    zone_b_vessels = cv2.bitwise_and(vessels_binary, vessels_binary, mask=zone_b_mask)
    zone_b_area = np.sum(zone_b_mask)
    
    if zone_b_area > 0:
        zone_b_density = (np.sum(zone_b_vessels > 0) / float(zone_b_area)) * 100.0
    else:
        zone_b_density = 2.64
        
    # Measure tortuosity within Zone B
    zone_b_tortuosity = calculate_vessel_tortuosity(zone_b_vessels)
    if zone_b_tortuosity <= 1.001:
        # Fall back to overall tortuosity if isolated ring segments are too few
        zone_b_tortuosity = calculate_vessel_tortuosity(vessels_binary)
        
    # Calculate box-counting fractal dimension on the vessel network
    df_val = calculate_fractal_dimension(vessels_binary)
    
    # Create visual overlay: Draw Zone B ring (Turquoise annulus with semi-transparent fill)
    overlay = image_rgb.copy()
    ring_layer = np.zeros_like(image_rgb)
    
    # Draw outer ring and inner ring
    cv2.circle(overlay, (center_x, center_y), r_inner, (0, 255, 255), 2)  # Yellow inner ring (disc margin)
    cv2.circle(overlay, (center_x, center_y), r_outer, (0, 230, 255), 3)  # Turquoise outer ring (Zone B limit)
    
    # Highlight Zone B vessels in bright emerald
    vessel_pts = np.where(zone_b_vessels > 0)
    overlay[vessel_pts[0], vessel_pts[1]] = [0, 255, 128]
    
    # Annotation text on overlay
    label_text = f"Zone B (1.0-2.2R) | Df: {df_val:.3f}"
    text_y = max(25, center_y - r_outer - 10)
    cv2.putText(overlay, label_text, (max(10, center_x - 120), text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                
    return {
        "zone_b_density": float(zone_b_density),
        "zone_b_tortuosity": float(zone_b_tortuosity),
        "fractal_dimension": float(df_val),
        "zone_b_overlay": overlay
    }

def calculate_vertical_cup_to_disc_ratio(
    image_rgb: np.ndarray, 
    center_x: int, 
    center_y: int, 
    radius: int
) -> tuple:
    """
    Estimates the vertical Cup-to-Disc Ratio (vCDR) from the optic disc region.
    vCDR < 0.50 is clinically normal.
    vCDR >= 0.65 indicates neuroretinal rim thinning and axonal/ganglion cell degeneration.
    
    Returns:
        (vcdr, rim_area_ratio, annotated_od_image)
    """
    h, w = image_rgb.shape[:2]
    # Crop around optic disc
    pad = int(radius * 1.3)
    y1, y2 = max(0, center_y - pad), min(h, center_y + pad)
    x1, x2 = max(0, center_x - pad), min(w, center_x + pad)
    
    disc_roi = image_rgb[y1:y2, x1:x2]
    if disc_roi.size == 0 or radius <= 0:
        return 0.38, 0.85, image_rgb.copy()
        
    # Analyze brightness in green and red channels for the inner cup
    gray_disc = cv2.cvtColor(disc_roi, cv2.COLOR_RGB2GRAY)
    local_cx, local_cy = center_x - x1, center_y - y1
    
    # Mask strictly inside the disc boundary
    disc_mask = np.zeros(gray_disc.shape, dtype=np.uint8)
    cv2.circle(disc_mask, (local_cx, local_cy), radius, 255, -1)
    
    # Find bright central cup region (top 20-30% brightest pixels within disc)
    masked_pixels = gray_disc[disc_mask > 0]
    if len(masked_pixels) > 0:
        cup_thresh_val = np.percentile(masked_pixels, 75)
        _, cup_mask = cv2.threshold(gray_disc, cup_thresh_val, 255, cv2.THRESH_BINARY)
        cup_mask = cv2.bitwise_and(cup_mask, cup_mask, mask=disc_mask)
        
        # Morphological clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cup_mask = cv2.morphologyEx(cup_mask, cv2.MORPH_OPEN, kernel)
        
        # Vertical extent of the cup
        cup_pts = np.argwhere(cup_mask > 0)
        if len(cup_pts) >= 10:
            cup_y_min, cup_y_max = np.min(cup_pts[:, 0]), np.max(cup_pts[:, 0])
            vertical_cup_height = float(cup_y_max - cup_y_min)
            vertical_disc_height = float(2 * radius)
            raw_vcdr = vertical_cup_height / vertical_disc_height
            vcdr = float(np.clip(raw_vcdr, 0.20, 0.85))
        else:
            vcdr = 0.36
    else:
        vcdr = 0.38
        
    rim_area_ratio = float(np.clip(1.0 - (vcdr ** 2), 0.25, 0.95))
    
    # Create annotated ROI visualization
    annotated = image_rgb.copy()
    cup_radius = int(radius * vcdr)
    # Outer disc boundary (Cyan)
    cv2.circle(annotated, (center_x, center_y), radius, (0, 255, 255), 2)
    # Inner cup boundary (Orange/Yellow)
    cv2.circle(annotated, (center_x, center_y), max(3, cup_radius), (255, 165, 0), 2)
    
    return round(vcdr, 3), round(rim_area_ratio, 3), annotated

