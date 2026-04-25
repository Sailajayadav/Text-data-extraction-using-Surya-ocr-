from PIL import Image
from surya.foundation import FoundationPredictor
from surya.detection import DetectionPredictor
from surya.recognition import RecognitionPredictor
import re

# INIT
foundation_model = FoundationPredictor()
rec_model = RecognitionPredictor(foundation_model)
det_model = DetectionPredictor()


# -------------------------------
# CLEAN NOISE LINES
# -------------------------------
def is_valid_text(text):
    text = text.strip()

    # remove very short junk
    if len(text) < 3:
        return False

    # remove symbols-only lines
    if re.fullmatch(r"[^\w]+", text):
        return False

    # remove random numbers/noise
    if re.fullmatch(r"[\d\s\.\-]+", text):
        return False

    return True


# -------------------------------
# HANDWRITTEN OCR
# -------------------------------
def extract_handwritten_text(image_path):
    try:
        image = Image.open(image_path).convert("RGB")

        results = rec_model([image], det_predictor=det_model)

        # SORT by vertical position (top → bottom)
        lines = sorted(
            results[0].text_lines,
            key=lambda x: x.bbox[1]
        )

        cleaned_lines = []

        for line in lines:
            text = line.text.strip()

            if is_valid_text(text):
                cleaned_lines.append(text)

        return cleaned_lines

    except Exception as e:
        print("OCR error:", e)
        return []


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    image_path = "lavanya.jpeg"

    texts = extract_handwritten_text(image_path)

    print("\n===== CLEANED HANDWRITTEN TEXT =====\n")
    for i, line in enumerate(texts, 1):
        print(f"{i}: {line}")