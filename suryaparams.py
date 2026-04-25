from dotenv import load_dotenv
import os
import json
import re
import time
import pandas as pd
from PIL import Image
from openai import OpenAI

# Surya OCR
from surya.foundation import FoundationPredictor
from surya.detection import DetectionPredictor
from surya.recognition import RecognitionPredictor


# -------------------------------
# INIT
# -------------------------------
load_dotenv()

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_API_KEY")
)

foundation_model = FoundationPredictor()
rec_model = RecognitionPredictor(foundation_model)
det_model = DetectionPredictor()


# -------------------------------
# SORTING (ORDER FIX)
# -------------------------------
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', s)]


# -------------------------------
# CLEANING
# -------------------------------
def clean_text_fields(data):
    cleaned = {}

    for k, v in data.items():
        if isinstance(v, list):
            v = ", ".join([str(i) for i in v])
        if v is None:
            v = ""

        v = str(v).strip()
        v = re.sub(r"\s+", " ", v)
        cleaned[k] = v

    # EMAIL
    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", cleaned.get("Email", ""))
    cleaned["Email"] = ", ".join(sorted(set([e.lower() for e in emails])))

    # PHONE
    phones = re.findall(r"\+?\d[\d\s\-]{8,}", cleaned.get("Phone", ""))
    cleaned["Phone"] = ", ".join(sorted(set([re.sub(r"[^\d+]", "", p) for p in phones])))

    # NAME
    cleaned["Name"] = re.sub(r"[^a-zA-Z\s.]", "", cleaned.get("Name", "")).title()

    # DESIGNATION
    cleaned["Designation"] = re.sub(r"[^a-zA-Z\s]", "", cleaned.get("Designation", "")).title()

    # ORGANIZATION
    cleaned["Organization"] = re.sub(r"[^a-zA-Z0-9\s&.,]", "", cleaned.get("Organization", "")).title()

    if not cleaned.get("Category"):
        cleaned["Category"] = "Other"

    return cleaned


# -------------------------------
# DOMAIN DETECTION
# -------------------------------
def detect_domain(text):
    text = text.lower()

    if "gov" in text or "ministry" in text:
        return "Government"
    elif "university" in text or "college" in text:
        return "Education"
    elif "hospital" in text:
        return "Healthcare"
    elif "technology" in text:
        return "IT"

    return "Other"


# -------------------------------
# LLM EXTRACTION
# -------------------------------
def extract_with_llm(texts):

    text = "\n".join(texts)
    domain = detect_domain(text)

    prompt = f"""
Extract structured data from visiting card.

Return ONLY JSON:

{{
 "Name": "",
 "Email": "",
 "Phone": "",
 "Designation": "",
 "Organization": "",
 "Category": ""
}}

Text:
{text}
"""

    try:
        res = client.chat.completions.create(
            model="Qwen/Qwen2.5-7B-Instruct:featherless-ai",
            messages=[
                {"role": "system", "content": "Return JSON only"},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        content = res.choices[0].message.content
        match = re.search(r"\{.*\}", content, re.DOTALL)

        if match:
            data = json.loads(match.group())
            data["Category"] = domain
            return data

    except Exception as e:
        print("LLM error:", e)

    return {}


# -------------------------------
# SURYA OCR
# -------------------------------
def extract_text(image_path):
    try:
        image = Image.open(image_path)

        results = rec_model([image], det_predictor=det_model)
        

        texts = [
            line.text
            for line in results[0].text_lines
            if line.text.strip()
        ]

        return texts

    except Exception as e:
        print("OCR error:", e)
        return []


# -------------------------------
# PIPELINE (ONE IMAGE)
# -------------------------------
def process_single_image(image_path):

    # Step 1: OCR
    texts = extract_text(image_path)
    if not texts:
        return None

    print("OCR Text:", texts)

    # Step 2: LLM
    data = extract_with_llm(texts)
    if not data:
        return None

    # Step 3: Cleaning
    cleaned = clean_text_fields(data)

    return cleaned


# -------------------------------
# APPEND TO EXCEL
# -------------------------------
def append_to_excel(data, file="surya_contacts1.xlsx"):

    try:
        new_df = pd.DataFrame([data])

        if os.path.exists(file):
            existing_df = pd.read_excel(file)
            updated_df = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            updated_df = new_df

        updated_df.fillna("", inplace=True)
        updated_df.to_excel(file, index=False)

        print(" Row added successfully to Excel")

    except Exception as e:
        print(" Failed to add row to Excel")
        print("Error:", e)

# -------------------------------
# MAIN PROCESS (ORDERED)
# -------------------------------
def process(folder="Folder2"):

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    

    files.sort(key=natural_sort_key)

    total_time = 0
    count = 0
    success = 0   #  moved outside loop
    fail = 0      #  moved outside loop

    for f in files:

        path = os.path.join(folder, f)
        print("\nProcessing:", path)

        start = time.time()

        data = process_single_image(path)

        end = time.time()

        latency = end - start
        total_time += latency
        count += 1

        print(f"⏱ Time per image: {latency:.2f} sec")

        if data:
            success += 1
            append_to_excel(data)
        else:
            fail += 1

    #  AFTER LOOP (correct place)
    print("\n RELIABILITY")
    print(f"Total Time: {total_time:.2f} sec")
    print(f"Avg Time/Image: {total_time/count:.2f} sec")

    print("\n SPEED METRICS")
    print(f"Total Images: {count}")
    print(f"Successful: {success}")
    print(f"Failed: {fail}")
    print(f"Success Rate: {success/count:.2f}")


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    process()



