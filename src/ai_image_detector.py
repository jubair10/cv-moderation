from transformers import AutoFeatureExtractor, AutoModelForImageClassification
from PIL import Image
import torch
from .utils import load_image



class AIImageDetector:
    def __init__(self, model_name: str = "umm-maybe/AI-image-detector", device: str = None):
        """
        AI Image Detector using a Hugging Face model.
        
        Args:
            model_name (str): Hugging Face model ID.
            device (str): "cuda", "mps", or "cpu". Defaults to auto-detect.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        # Load model & extractor
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def predict(self, image_paths: list, threshold=0.5) -> dict:
        """
        Predict if images are AI-generated.

        Args:
            image_paths (list): List of image paths or objects.
            threshold (float): Threshold to decide AI-generated verdict.

        Returns:
            list: List of dicts per image with scores and verdict.
        """
        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        results = []
        for path in image_paths:
            img = load_image(path)
            inputs = self.extractor(images=img, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

            results.append({
                "image_path": path,
                "AI_generated_score": float(probs[1]),
                "Verdict": float(probs[1]) > threshold
            })

        return results

# Example usage
if __name__ == "__main__":
    detector = AIImageDetector()
    result = detector.predict("images.jpg")
    print(result)
