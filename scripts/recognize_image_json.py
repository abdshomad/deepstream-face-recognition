import json
import os
import sys

import cv2
import faiss
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__)))

from face_alignment import FaceAligment
from face_detector import FaceDetector
from feature_extractor import FeatureExtractor


def recognize_image(
    image_path: str,
    output_path: str,
    faiss_path: str = "faiss.index",
    label_path: str = "labels.txt",
    threshold: float = 0.4,
):
    assert os.path.exists(image_path), f"Image not found: {image_path}"

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    detector_engine = os.path.join(
        base_dir, "samples", "engines", "Primary_Detector", "yolov7-tiny41-nms-trt.trt"
    )
    rec_engine = os.path.join(
        base_dir,
        "samples",
        "engines",
        "Secondary_Recognition",
        "webface_r50_norm_dynamic_simplify_cleanup.trt",
    )

    face_detector = FaceDetector(detector_engine)
    feature_extractor = FeatureExtractor(rec_engine)
    face_alignment = FaceAligment()

    bboxes, scores, landmarks, image_origin = face_detector(image_path)

    index = None
    labels = []
    if os.path.exists(faiss_path) and os.path.exists(label_path):
        try:
            index = faiss.read_index(faiss_path)
            with open(label_path, "r") as f:
                labels = [line.strip() for line in f if line.strip()]
        except Exception:
            index = None
            labels = []

    annotated = cv2.cvtColor(image_origin.copy(), cv2.COLOR_RGB2BGR)
    results = []

    for i in range(len(bboxes)):
        bbox = bboxes[i].copy()
        score = float(scores[i])
        landmark = landmarks[i].copy()

        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

        # Expand crop slightly for alignment
        cx1 = max(0, x1 - int((x2 - x1) * 0.15))
        cy1 = max(0, y1 - int((y2 - y1) * 0.15))
        cx2 = min(x2 + int((x2 - x1) * 0.15), image_origin.shape[1])
        cy2 = min(y2 + int((y2 - y1) * 0.15), image_origin.shape[0])

        image_crop = image_origin.copy()[cy1:cy2, cx1:cx2, :]
        if image_crop.size == 0:
            continue

        lm = landmark.copy()
        lm[0::2] -= cx1
        lm[1::2] -= cy1

        origin_shape = image_crop.shape[:2]
        scale_ratio = max(112.0 / origin_shape[0], 112.0 / origin_shape[1])
        image_crop = cv2.resize(image_crop, None, fx=scale_ratio, fy=scale_ratio)
        lm[0::2] *= image_crop.shape[1] / origin_shape[1]
        lm[1::2] *= image_crop.shape[0] / origin_shape[0]

        image_align = face_alignment(image_crop, lm)
        feat = feature_extractor(image_align)
        feat = np.expand_dims(feat, axis=0).astype("float32")
        faiss.normalize_L2(feat)

        name = "Unknown"
        similarity = 0.0
        if index is not None and index.ntotal > 0 and len(labels) > 0:
            D, I = index.search(feat, 1)
            similarity = float(D[0][0])
            idx = int(I[0][0])
            if 0 <= idx < len(labels) and similarity >= threshold:
                name = labels[idx]

        color = (46, 204, 113) if name != "Unknown" else (60, 76, 231)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"{name} ({similarity:.2f})" if name != "Unknown" else f"Unknown ({similarity:.2f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(
            annotated, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        results.append(
            {
                "name": name,
                "similarity": round(similarity, 4),
                "det_score": round(score, 4),
                "bbox": [x1, y1, x2, y2],
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cv2.imwrite(output_path, annotated)

    payload = {
        "faces": results,
        "count": len(results),
        "output_path": output_path,
        "index_total": int(index.ntotal) if index is not None else 0,
    }
    print("RESULT_JSON:" + json.dumps(payload))


if __name__ == "__main__":
    img_path = sys.argv[1]
    out_path = sys.argv[2]
    thresh = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
    recognize_image(img_path, out_path, "faiss.index", "labels.txt", thresh)
