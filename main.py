import cv2
import numpy as np
import os
from pathlib import Path
from sklearn.cluster import DBSCAN
from skimage.metrics import structural_similarity as ssim
import csv

# ======================================================================
# LOGO GRID DETECTOR WITH FEATURE ALIGNMENT
# ======================================================================
class LogoGridDetector:
    def __init__(self, image_path):
        self.image_path = image_path
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")

        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.grid_cells = []
        self.rows = 0
        self.cols = 0

    # ------------------------------------------------------------------
    # TEMPLATE MATCHING
    # ------------------------------------------------------------------
    def detect_logos_by_template(self, template_image, threshold=0.5):
        h, w = template_image.shape[:2]
        result = cv2.matchTemplate(self.gray, template_image, cv2.TM_CCOEFF_NORMED)
        locations = np.where(result >= threshold)
        matches = list(zip(*locations[::-1]))  # (x, y)
        matches_nms = self._non_max_suppression(matches, w, h, overlap_thresh=0.3)
        print(f"Found {len(matches_nms)} logo matches using reference template")
        return [(x, y, w, h) for x, y in matches_nms]

    # ------------------------------------------------------------------
    # NON-MAXIMUM SUPPRESSION
    # ------------------------------------------------------------------
    def _non_max_suppression(self, boxes, w, h, overlap_thresh=0.3):
        if len(boxes) == 0:
            return []
        boxes = np.array(boxes)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = x1 + w
        y2 = y1 + h
        areas = w * h
        idxs = np.argsort(y1)
        pick = []
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            w_overlap = np.maximum(0, xx2 - xx1)
            h_overlap = np.maximum(0, yy2 - yy1)
            overlap = (w_overlap * h_overlap) / areas
            idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))
        return boxes[pick].tolist()

    # ------------------------------------------------------------------
    # GRID ORGANIZATION
    # ------------------------------------------------------------------
    def organize_into_grid(self, bboxes):
        if not bboxes:
            return []

        centers = np.array([[x + w / 2, y + h / 2] for x, y, w, h in bboxes])
        y_coords = centers[:, 1].reshape(-1, 1)
        x_coords = centers[:, 0].reshape(-1, 1)
        y_labels = DBSCAN(eps=20, min_samples=1).fit(y_coords).labels_
        x_labels = DBSCAN(eps=20, min_samples=1).fit(x_coords).labels_
        self.rows = len(np.unique(y_labels))
        self.cols = len(np.unique(x_labels))
        print(f"Organized into grid: {self.rows} rows × {self.cols} columns")
        unique_rows = sorted(np.unique(y_labels), key=lambda r: np.mean(centers[y_labels == r, 1]))
        unique_cols = sorted(np.unique(x_labels), key=lambda c: np.mean(centers[x_labels == c, 0]))
        row_map = {old: new for new, old in enumerate(unique_rows)}
        col_map = {old: new for new, old in enumerate(unique_cols)}
        self.grid_cells = []
        for i, (x, y, w, h) in enumerate(bboxes):
            row = row_map[y_labels[i]]
            col = col_map[x_labels[i]]
            cell_img = self.image[y:y + h, x:x + w]
            self.grid_cells.append({
                "row": row,
                "col": col,
                "bbox": (x, y, x + w, y + h),
                "image": cell_img
            })
        return self.grid_cells

    # ------------------------------------------------------------------
    # FEATURE ALIGNMENT AND PIXEL MISMATCH
    # ------------------------------------------------------------------
    def detect_mismatches(self, template_img, diff_threshold=50):
        mismatches = []
        orb = cv2.ORB_create(500)
        kp1, des1 = orb.detectAndCompute(template_img, None)

        for cell in self.grid_cells:
            logo_img = cell["image"]
            logo_gray = cv2.cvtColor(logo_img, cv2.COLOR_BGR2GRAY)
            kp2, des2 = orb.detectAndCompute(logo_gray, None)

            # Match features
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            if des2 is None or len(des2) < 2:
                cell["diff_pixels"] = 1.0
                mismatches.append(cell)
                continue
            matches = bf.match(des1, des2)
            if len(matches) < 4:
                cell["diff_pixels"] = 1.0
                mismatches.append(cell)
                continue

            pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
            H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
            if H is None:
                cell["diff_pixels"] = 1.0
                mismatches.append(cell)
                continue

            warped_template = cv2.warpPerspective(template_img, H, (logo_gray.shape[1], logo_gray.shape[0]))
            diff = cv2.absdiff(logo_gray, warped_template)
            _, diff_bin = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)
            diff_ratio = np.sum(diff_bin > 0) / (diff_bin.shape[0] * diff_bin.shape[1])
            cell["diff_pixels"] = diff_ratio
            if diff_ratio > 0.05:  # can adjust threshold here
                mismatches.append(cell)

        print(f"Detected {len(mismatches)} mismatched logos using pixel overlay method")
        return mismatches

    # ------------------------------------------------------------------
    # VISUALIZATION FUNCTIONS
    # ------------------------------------------------------------------
    def visualize_detections(self, output_path):
        vis = self.image.copy()
        for cell in self.grid_cells:
            x1, y1, x2, y2 = cell["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"{cell['row']},{cell['col']}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
        cv2.imwrite(output_path, vis)
        print(f"Saved detection visualization → {output_path}")

    def visualize_mismatches(self, output_path, mismatches):
        vis = self.image.copy()
        for cell in self.grid_cells:
            x1, y1, x2, y2 = cell["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        for cell in mismatches:
            x1, y1, x2, y2 = cell["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(vis, f"{cell['row']},{cell['col']}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        cv2.imwrite(output_path, vis)
        print(f"Saved mismatches visualization → {output_path}")

    def save_individual_logos(self, output_dir):
        Path(output_dir).mkdir(exist_ok=True)
        for cell in self.grid_cells:
            name = f"logo_r{cell['row']:02d}_c{cell['col']:02d}.png"
            cv2.imwrite(os.path.join(output_dir, name), cell["image"])
        print(f"Saved {len(self.grid_cells)} logos → {output_dir}")

    def create_grid_montage(self, output_path, padding=10):
        if not self.grid_cells:
            return
        widths = [c["image"].shape[1] for c in self.grid_cells]
        heights = [c["image"].shape[0] for c in self.grid_cells]
        cell_w = int(np.median(widths))
        cell_h = int(np.median(heights))
        montage_h = self.rows * cell_h + (self.rows + 1) * padding
        montage_w = self.cols * cell_w + (self.cols + 1) * padding
        montage = np.ones((montage_h, montage_w, 3), dtype=np.uint8) * 255
        for cell in self.grid_cells:
            y = cell["row"] * (cell_h + padding) + padding
            x = cell["col"] * (cell_w + padding) + padding
            resized = cv2.resize(cell["image"], (cell_w, cell_h))
            montage[y:y+cell_h, x:x+cell_w] = resized
        cv2.imwrite(output_path, montage)
        print(f"Saved grid montage → {output_path}")

# ======================================================================
# HELPER FUNCTIONS
# ======================================================================
def load_reference_template(path):
    if not os.path.exists(path):
        raise ValueError("Template not found")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to load reference template: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"Loaded reference template ({gray.shape[1]}×{gray.shape[0]})")
    return gray

def process_single_image(image_path, output_dir, template):
    print(f"\nProcessing: {image_path}")
    detector = LogoGridDetector(image_path)
    bboxes = detector.detect_logos_by_template(template_image=template, threshold=0.35)
    if not bboxes:
        print("No logos detected.")
        return False
    detector.organize_into_grid(bboxes)
    base = Path(image_path).stem
    out = Path(output_dir) / base
    out.mkdir(parents=True, exist_ok=True)

    # Visualize detections
    detector.visualize_detections(out / "detections.jpg")

    # Save individual logos
    detector.save_individual_logos(out / "extracted_logos")

    # Create montage
    detector.create_grid_montage(out / "grid_montage.jpg")

    # Detect mismatches using overlay alignment
    mismatches = detector.detect_mismatches(template_img=template)
    detector.visualize_mismatches(out / "mismatch_overlay.jpg", mismatches)

    # Save scores CSV
    csv_path = out / "logo_scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Row", "Col", "DiffRatio"])
        for cell in detector.grid_cells:
            writer.writerow([cell["row"], cell["col"], round(cell.get("diff_pixels", 0), 4)])
    print(f"Saved logo scores → {csv_path}")

    print("✓ Done")
    return True

# ======================================================================
# MAIN
# ======================================================================
def main():
    INPUT_FOLDER = "test_images"
    OUTPUT_FOLDER = "output_results"
    TEMPLATE_PATH = r"C:\Users\vipul\OneDrive\Desktop\Idea8\DefectDetection\ref_image.jpg"

    template = load_reference_template(TEMPLATE_PATH)
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)

    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"]:
        images.extend(Path(INPUT_FOLDER).glob(ext))
        images.extend(Path(INPUT_FOLDER).glob(ext.upper()))

    if not images:
        print("No images found.")
        return

    for img in images:
        process_single_image(str(img), OUTPUT_FOLDER, template)

if __name__ == "__main__":
    main()
