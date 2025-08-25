from PIL import Image
import requests
import base64
import io



def load_image(source):
    if source.startswith("http://") or source.startswith("https://"):
        # Load from URL
        return Image.open(requests.get(source, stream=True).raw).convert("RGB")
    elif source.startswith("data:image"):
        # Handle Base64 Data URI format
        header, base64_data = source.split(",", 1)
        image_data = base64.b64decode(base64_data)
        return Image.open(io.BytesIO(image_data)).convert("RGB")
    else:
        try:
            # Try opening as a file path
            return Image.open(source).convert("RGB")
        except:
            # Handle plain base64 without data URI
            image_data = base64.b64decode(source)
            return Image.open(io.BytesIO(image_data)).convert("RGB")





__dict__ = {
    "load_image": load_image
}