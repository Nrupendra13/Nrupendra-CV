import cv2
import numpy as np
import os
from pathlib import Path


def load_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    return img


# ── 1. Thresholding-based segmentation ───────────────────────────────────────
def threshold_segmentation(img: np.ndarray) -> np.ndarray:
    """Isolate bright number plate regions via adaptive thresholding."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=2
    )
    return thresh


# ── 2. Region growing from a seed ────────────────────────────────────────────
def region_growing(img: np.ndarray, seed: tuple, threshold: int = 15) -> np.ndarray:
    """Grow a region from seed pixel based on intensity similarity."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)
    seed_val = int(gray[seed[1], seed[0]])

    stack = [seed]
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= w or y < 0 or y >= h:
            continue
        if visited[y, x]:
            continue
        visited[y, x] = True
        if abs(int(gray[y, x]) - seed_val) <= threshold:
            mask[y, x] = 255
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                stack.append((x+dx, y+dy))
    return mask


# ── 3. Edge-based segmentation (Canny + contours) ────────────────────────────
def edge_segmentation(img: np.ndarray):
    """Detect plate candidate regions using Canny edges and contours."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blurred, 30, 200)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate_contour = None
    for c in contours:
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * perimeter, True)
        if len(approx) == 4:   # rectangular shape = likely a plate
            plate_contour = approx
            break

    return edges, plate_contour


# ── 4. Harris corner detection ────────────────────────────────────────────────
def harris_corner_detection(img: np.ndarray) -> np.ndarray:
    """Detect corners corresponding to plate boundaries and char junctions."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    corners = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    corners = cv2.dilate(corners, None)

    result = img.copy()
    result[corners > 0.01 * corners.max()] = [0, 0, 255]  # mark in red
    return result, corners


# ── 5. Combined pipeline: segment → corners → extract ROI ────────────────────
def extract_plate_roi(img: np.ndarray) -> np.ndarray | None:
    """
    Full pipeline:
    1. Edge segmentation to find rectangular plate contour
    2. Harris corners within that region for precise boundary
    3. Perspective correction and crop
    """
    edges, plate_contour = edge_segmentation(img)

    if plate_contour is None:
        # Fallback: threshold segmentation
        thresh = threshold_segmentation(img)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        return img[y:y+h, x:x+w]

    # Perspective correction using the 4 corner points
    pts = plate_contour.reshape(4, 2).astype(np.float32)
    pts = _order_points(pts)

    (tl, tr, br, bl) = pts
    width  = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img, M, (width, height))
    return warped


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order points: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


# ── 6. Normalize and resize for model input ───────────────────────────────────
def preprocess_for_model(img: np.ndarray, target_size=(224, 224)) -> np.ndarray:
    """Resize + normalize to [0,1] float32 for model input."""
    resized = cv2.resize(img, target_size)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


# ── 7. Quick test / visualization ─────────────────────────────────────────────
def visualize_pipeline(image_path: str, save_dir: str = "outputs/"):
    os.makedirs(save_dir, exist_ok=True)
    img = load_image(image_path)

    thresh = threshold_segmentation(img)
    edges, contour = edge_segmentation(img)
    corners_img, _ = harris_corner_detection(img)
    roi = extract_plate_roi(img)

    cv2.imwrite(f"{save_dir}/thresh.jpg", thresh)
    cv2.imwrite(f"{save_dir}/edges.jpg", edges)
    cv2.imwrite(f"{save_dir}/corners.jpg", corners_img)

    if roi is not None:
        cv2.imwrite(f"{save_dir}/roi.jpg", roi)
        print(f"ROI extracted: {roi.shape}")
    else:
        print("No plate ROI found")

    # Draw contour on original
    if contour is not None:
        vis = img.copy()
        cv2.drawContours(vis, [contour], -1, (0, 255, 0), 3)
        cv2.imwrite(f"{save_dir}/contour.jpg", vis)

    print(f"Pipeline outputs saved to {save_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        visualize_pipeline(sys.argv[1])
    else:
        print("Usage: python cv_pipeline.py <image_path>")