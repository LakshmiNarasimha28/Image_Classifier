# download_images.py

import os
import requests
import time
from duckduckgo_search import DDGS
from PIL import Image
from io import BytesIO

def download_images_for_class(class_name, category, num_images, output_dir="data"):
    save_path = os.path.join(output_dir, category, class_name)
    os.makedirs(save_path, exist_ok=True)
    print(f"[INFO] Downloading {num_images} images for '{category}/{class_name}'...")

    with DDGS() as ddgs:
        results = ddgs.images(keywords=f"{class_name} photo", max_results=num_images)

        for idx, result in enumerate(results):
            try:
                image_url = result["image"]
                response = requests.get(image_url, timeout=5)

                # Try opening and resizing the image
                img = Image.open(BytesIO(response.content)).convert("RGB")
                img = img.resize((224, 224))

                # Generate a unique filename using timestamp
                timestamp = int(time.time() * 1000)
                filename = f"{class_name}_{idx+1}_{timestamp}.jpg"
                filepath = os.path.join(save_path, filename)

                img.save(filepath)
            except Exception as e:
                print(f"[WARNING] Failed to download image {idx+1} for {class_name}: {e}")

def main():
    # Define your categories and class labels
    categories = {
        "animals": ["cat", "dog"],
        "landscapes": ["beach", "city"],
        "objects": ["chair","mobiles"]
    }

    for category, class_list in categories.items():
        for cls in class_list:
            download_images_for_class(cls, category, num_images=20)

if __name__ == "__main__":
    main()
