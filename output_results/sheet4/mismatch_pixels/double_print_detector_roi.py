#!/usr/bin/env python3
"""
Double print (ghosting) detection WITHOUT reference image.

Key improvement:
- Don't score the whole sheet (repeated patterns cause false similarity).
- Auto-find text/logo ROIs and score ghosting in those ROIs.
- Final sheet score = max ROI ghost score.

Pipeline:
1) Warp sheet to flat rectangle (largest contour)
2) Create print mask (adaptive threshold)
3) Auto-find ROIs (connected components of print)
4) For each ROI:
   A) Stroke thickness (skeleton + distance transform)
   B) Shadow-edge overlap at small shifts (non-zero peak)
5) PASS/FAIL based on threshold

Usage:
  pip install opencv-python numpy
  python double_print_detector_roi.py --image photo.jpg --out debug.jpg --threshold 1.2

Tip:
  Threshold depends on your camera/lighting. Start with 1.2~2.0 and calibrate with samples.
"""

import argparse
import sys
from dataclasses import dataclass
import cv2
import numpy as np


# ----------------------------
# Helpers
# ----------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # TL
    rect[2] = pts[np.argmax(s)]      # BR
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # TR
    rect[3] = pts[np.argmax(diff)]   # BL
    return rect


def safe_resize(img: np.ndarray, max_side: int = 2200) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def skeletonize(binary_255: np.ndarray) -> np.ndarray:
    skel = np.zeros(binary_255.shape, np.uint8)
    temp = binary_255.copy()
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(temp, element)
        opened = cv2.dilate(eroded, element)
        subset = cv2.subtract(temp, opened)
        skel = cv2.bitwise_or(skel, subset)
        temp = eroded.copy()
        if cv2.countNonZero(temp) == 0:
            break
    return skel


# ----------------------------
# Step 1: Warp sheet (perspective correction)
# ----------------------------
def warp_sheet(image_bgr: np.ndarray, out_w: int = 2000, out_h: int = 3000) -> np.ndarray:
    img = image_bgr.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 120)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contours found. Improve lighting or make sheet border clearer.")

    c = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)

    if len(approx) != 4:
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        approx = box.reshape(-1, 1, 2).astype(np.int32)

    pts = approx.reshape(4, 2).astype("float32")
    rect = order_points(pts)

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, M, (out_w, out_h))
    return warped


# ----------------------------
# Step 2: Build print mask (no reference)
# ----------------------------
def build_print_mask(warped_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 5
    )

    # Ensure print is white
    if np.mean(thr) > 127:
        thr = cv2.bitwise_not(thr)

    # Clean small noise
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(thr, cv2.MORPH_OPEN, k, iterations=1)

    return mask


# ----------------------------
# Step 3: Auto-ROI detection
# ----------------------------
def find_text_rois(mask_255: np.ndarray):
    """
    Find ROIs where text/logos exist using connected components.
    We filter by size/aspect so we keep meaningful print blocks.
    """
    # Merge letters into blocks
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 25))
    merged = cv2.morphologyEx(mask_255, cv2.MORPH_CLOSE, k, iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats((merged > 0).astype(np.uint8), connectivity=8)

    rois = []
    H, W = mask_255.shape

    for i in range(1, num):
        x, y, w, h, area = stats[i]

        # Filter: remove tiny noise + huge border-like areas
        if area < 8000:
            continue
        if w < 120 or h < 80:
            continue
        if w > W * 0.8 or h > H * 0.8:
            continue

        # Keep ROIs around your repeated print blocks
        rois.append((x, y, w, h))

    # If too many, keep the biggest few (most stable)
    rois = sorted(rois, key=lambda r: r[2] * r[3], reverse=True)[:12]

    return rois


# ----------------------------
# Step 4: Ghost score inside ROI
# ----------------------------
@dataclass
class RoiScore:
    x: int
    y: int
    w: int
    h: int
    thickness: float
    shadow: float
    score: float
    best_dx: int
    best_dy: int


def roi_ghost_score(warped_bgr: np.ndarray, mask_255: np.ndarray, roi) -> RoiScore:
    x, y, w, h = roi
    roi_bgr = warped_bgr[y:y+h, x:x+w]
    roi_mask = mask_255[y:y+h, x:x+w]

    # --- Thickness (skeleton + dist transform) ---
    dist = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 3)
    skel = skeletonize(roi_mask)
    pts = dist[skel > 0]
    thickness = float(np.mean(pts)) if pts.size else 0.0

    # --- Shadow-edge overlap (use edges inside ROI only) ---
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 40, 120)

    e = (edges > 0).astype(np.uint8)
    base_sum = float(e.sum() + 1e-6)

    best = 0.0
    best_dx = 0
    best_dy = 0

    # small shifts typical for ghosting
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(e, shift=(dy, dx), axis=(0, 1))
            overlap = float((e & shifted).sum()) / base_sum
            if overlap > best:
                best = overlap
                best_dx = dx
                best_dy = dy

    # IMPORTANT: in repeated patterns, overlap can rise.
    # We strengthen thickness influence and require shadow to matter.
    # This combo works well for true double-print (thicker + second edge).
    score = (thickness * 0.9) + (best * 6.0)

    return RoiScore(x, y, w, h, thickness, best, score, best_dx, best_dy)


# ----------------------------
# Debug image
# ----------------------------
def draw_debug(warped_bgr: np.ndarray, mask_255: np.ndarray, roi_scores, final_status, final_score, threshold):
    out = warped_bgr.copy()

    def put_text(img, text, org, scale=0.8, thickness=2):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    put_text(out, f"{final_status} | score={final_score:.3f} | thr={threshold}", (20, 45), scale=1.0)

    # Draw top ROIs
    for rs in roi_scores[:8]:
        color = (0, 0, 255) if rs.score >= threshold else (0, 255, 0)
        cv2.rectangle(out, (rs.x, rs.y), (rs.x + rs.w, rs.y + rs.h), color, 3)
        put_text(out, f"s={rs.score:.2f} t={rs.thickness:.2f} sh={rs.shadow:.2f}", (rs.x + 6, rs.y + 28), scale=0.6)

    # Small mask preview in corner
    mask_small = cv2.resize(mask_255, (400, 600), interpolation=cv2.INTER_NEAREST)
    mask_small = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
    put_text(mask_small, "Print mask", (10, 30), scale=0.7)
    out[80:80+mask_small.shape[0], 20:20+mask_small.shape[1]] = mask_small

    return out


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Input photo path")
    ap.add_argument("--out", default="debug_output.jpg", help="Output debug image")
    ap.add_argument("--threshold", type=float, default=1.6, help="FAIL threshold (calibrate)")
    ap.add_argument("--warp_w", type=int, default=2000)
    ap.add_argument("--warp_h", type=int, default=3000)
    ap.add_argument("--no_resize", action="store_true")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print("ERROR: Cannot read image:", args.image)
        sys.exit(1)

    if not args.no_resize:
        img = safe_resize(img, max_side=2200)

    try:
        warped = warp_sheet(img, out_w=args.warp_w, out_h=args.warp_h)
    except Exception as e:
        print("ERROR: warp_sheet failed:", str(e))
        sys.exit(2)

    mask = build_print_mask(warped)
    rois = find_text_rois(mask)

    if not rois:
        print("ERROR: No ROIs found. Try adjusting ROI merge kernel or lighting.")
        sys.exit(3)

    scores = [roi_ghost_score(warped, mask, r) for r in rois]
    scores = sorted(scores, key=lambda s: s.score, reverse=True)

    final_score = float(scores[0].score)
    final_status = "FAIL (Double print)" if final_score >= args.threshold else "PASS"

    print("------ ROI Double Print Detection ------")
    print("Status:", final_status)
    print(f"Final score: {final_score:.4f} (threshold={args.threshold})")
    print("Top ROIs:")
    for i, s in enumerate(scores[:5], 1):
        print(f" {i}) ROI=({s.x},{s.y},{s.w},{s.h})  score={s.score:.4f}  thickness={s.thickness:.4f}  shadow={s.shadow:.4f}  dx={s.best_dx} dy={s.best_dy}")
    print("---------------------------------------")

    dbg = draw_debug(warped, mask, scores, final_status, final_score, args.threshold)
    cv2.imwrite(args.out, dbg)
    print("Saved debug:", args.out)


if __name__ == "__main__":
    main()
