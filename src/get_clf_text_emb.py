from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()


def generate_clf_text_embedding():

    text_model_name = os.environ["CLIP_MODEL_TEXT"]
    clf_texts = [
            "violent, Vulgar, Hatred, offensive-images, communal-violence, Nudity, Offensive, Signs, Images, Symbols, ideology",
            "non-violent eg. applicable gloablly, generic to all",
    ]

    text_model = SentenceTransformer(text_model_name)
    text_embeddings = text_model.encode(clf_texts)

    # cleanup
    del text_model
    torch.cuda.empty_cache()

    np.save("clf_text_embedding.npy", text_embeddings)

    return text_embeddings
