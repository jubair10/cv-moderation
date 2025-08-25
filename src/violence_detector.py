from transformers import pipeline
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
import os
import easyocr
from PIL import Image
import requests
import base64
import io
import numpy as np
import torch
from .get_clf_text_emb import generate_clf_text_embedding
from .utils import load_image

load_dotenv()


class ViolenceModel:
    def __init__(self):
        self.image_model_name = os.environ["CLIP_MODEL_IMAGE"]
        self.img_model = SentenceTransformer(self.image_model_name)
        self.reader = easyocr.Reader(['en'])
        self.text_classifier = pipeline("text-classification", model=os.environ["VIOLENCE_DETECTION_TEXT_MODEL"], framework="pt")

        if os.path.exists("clf_text_embedding.npy"):
            self.text_embeddings = np.load("clf_text_embedding.npy")
        else:
            self.text_embeddings = generate_clf_text_embedding()

    def detect_with_reason(self, image_paths: list):
        if not isinstance(image_paths, list):
            image_paths = [image_paths]

        pil_images = [
            img if isinstance(img, Image.Image) else load_image(img)
            for img in image_paths
        ]


        texts_per_image = []
        for img in pil_images:
            ocr_results = self.reader.readtext(np.array(img))
            texts = ""
            if ocr_results:
                texts = " ".join([res[1] for res in ocr_results])  # get only the text part
            texts_per_image.append(texts)

        text_violence_results  = [self.text_classifier(t) for t in texts_per_image]

        img_embeddings = self.img_model.encode(
            pil_images,                     # list of images
            convert_to_tensor=True,
            batch_size=4,                   # tune based on GPU
            show_progress_bar=True,
            num_workers=4                    
        )

        similarities = util.cos_sim(img_embeddings, self.text_embeddings)  # [num_images, 2]

        results = []
        for idx, scores in enumerate(similarities):
            violent_score = scores[0].item()
            nonviolent_score = scores[1].item()
            text_score = text_violence_results[idx]
            extracted_text  = texts_per_image[idx]

            # print for debug
            print(f"Image {idx + 1}:")
            print(f"  VIOLENT      : {violent_score:.4f}")
            print(f"  NON-VIOLENT  : {nonviolent_score:.4f}")
            print(f"  Text Score   : {text_score}")
            print()

            # save in dict
            results.append({
                "image_index": idx,
                "context-similarity": {
                    "violent": violent_score,
                    "non_violent": nonviolent_score
                },
                "visual-violence-prediction": "violent" if violent_score > nonviolent_score else "non_violent",
                "text-violence-score": text_score,
                "extracted_text": extracted_text 
            })
        return results


if __name__ == "__main__":
    vModel = ViolenceModel()
    print("-"*50)
    import time

    prev = time.perf_counter()
    vModel.detect_with_reason([
        "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/easyocr_framework.jpeg",
        "https://www.hachettebookgroup.com/wp-content/uploads/2024/01/9780465096626.jpg"
    ]
    )
    print("-"*50)
    print(f"Time taken: {time.perf_counter()-prev}")
