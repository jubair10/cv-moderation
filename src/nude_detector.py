from nudenet import NudeDetector
import cv2
from .utils import load_image
import numpy as np

nude_list = [
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "ARMPITS_EXPOSED",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
]

class NudeModel:
    def __init__(self):
        self.detector = NudeDetector()

    def detect_with_reasons(self, image_paths: list):
        """Args:
            image_paths (list): List of image paths or base64/URLs
        Returns:
            list of dicts per image with average score and reasons
        """
        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        pil_images = [np.array(load_image(p)) for p in image_paths]
        results = []

        for idx, img in enumerate(pil_images):
            boxes = self.detector.detect(img)
            reasons = []
            scores = []

            for box in boxes:
                cls = box.get("class")
                score = box.get("score", 0)
                if cls in nude_list:
                    reasons.append(f"{cls} ({score:.2f})")
                    scores.append(score)

            avg_score = sum(scores) / len(scores) if scores else 0

            results.append({
                "image_index": idx,
                "reasons": reasons,
                "avg_score": avg_score,
                "nudity_prediction": "nudity" if avg_score > 0 else "safe"
            })

        return results
    
if __name__ == "__main__":
    nude_detect = NudeModel()
    res = nude_detect.detect_with_reasons(["image.png"])
    print(res)
