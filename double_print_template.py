import cv2
import numpy as np
import argparse
import math

# ---------------------------------------------------
# Template matching based double-print detection
# ---------------------------------------------------

def suppress_region(score_map, center, w, h):
    x, y = center
    x1 = max(0, x - w)
    y1 = max(0, y - h)
    x2 = min(score_map.shape[1], x + w)
    y2 = min(score_map.shape[0], y + h)
    score_map[y1:y2, x1:x2] = -1.0
    return score_map


def detect_double_print(roi_bgr, tpl_gray, second_peak_thresh=0.70, max_offset=6):
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.GaussianBlur(roi_gray, (3, 3), 0)

    score = cv2.matchTemplate(
        roi_gray, tpl_gray, cv2.TM_CCOEFF_NORMED
    )

    # First peak
    _, best_val, _, best_loc = cv2.minMaxLoc(score)
    bx, by = best_loc

    # Second peak (after suppression)
    score2 = score.copy()
    score2 = suppress_region(score2, (bx, by), max_offset, max_offset)
    _, second_val, _, second_loc = cv2.minMaxLoc(score2)

    dx = second_loc[0] - bx
    dy = second_loc[1] - by
    dist = math.sqrt(dx * dx + dy * dy)

    defect = (second_val >= second_peak_thresh) and (dist <= max_offset)

    return defect, best_val, second_val, (dx, dy)


# ---------------------------------------------------
# Main
# ---------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Double-print detection using template matching")
    ap.add_argument("--image", required=True, help="Input sheet image")
    ap.add_argument("--template", required=True, help="Template image (logo/text crop)")
    ap.add_argument("--rows", type=int, default=5, help="Number of sticker rows")
    ap.add_argument("--cols", type=int, default=3, help="Number of sticker columns")
    ap.add_argument("--out", default="out.png", help="Output image")
    ap.add_argument("--peak2_thresh", type=float, default=0.70, help="Second peak threshold")
    ap.add_argument("--max_offset", type=int, default=6, help="Max pixel offset")

    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    tpl_gray = cv2.imread(args.template, cv2.IMREAD_GRAYSCALE)
    if tpl_gray is None:
        raise SystemExit(f"Cannot read template: {args.template}")

    tpl_gray = cv2.GaussianBlur(tpl_gray, (3, 3), 0)

    H, W = img.shape[:2]
    cell_h = H // args.rows
    cell_w = W // args.cols

    annotated = img.copy()
    defect_count = 0
    idx = 1

    for r in range(args.rows):
        for c in range(args.cols):
            y1 = r * cell_h
            y2 = (r + 1) * cell_h
            x1 = c * cell_w
            x2 = (c + 1) * cell_w

            roi = img[y1:y2, x1:x2]

            defect, best, second, (dx, dy) = detect_double_print(
                roi,
                tpl_gray,
                second_peak_thresh=args.peak2_thresh,
                max_offset=args.max_offset
            )

            color = (0, 0, 255) if defect else (0, 255, 0)
            if defect:
                defect_count += 1

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"#{idx} b:{best:.2f} s:{second:.2f} d:{dx},{dy}"
            cv2.putText(
                annotated,
                label,
                (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

            idx += 1

    cv2.imwrite(args.out, annotated)

    print("Done")
    print(f"Total stickers: {args.rows * args.cols}")
    print(f"Defective (double print): {defect_count}")
    print(f"Saved output: {args.out}")


if __name__ == "__main__":
    main()
