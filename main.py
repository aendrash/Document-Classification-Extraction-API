import re
import base64
import requests
import imghdr
import gdown
import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI
import json
from fastapi import FastAPI
from pydantic import BaseModel
import os
from typing import List, Dict, Any

app = FastAPI()

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------- config ----------
MODEL = "gpt-4o-mini"   # you chose option 2
DOWNLOAD_TIMEOUT = 30
download_dir = "/download"
output_dir = "/output"
os.makedirs(download_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)


# extract_file_id = Extracts the google drive file ID from different types of Drive URLs
def extract_file_id(drive_url: str) -> str:
    if "/d/" in drive_url:
        return drive_url.split("/d/")[1].split("/")[0]
    # fallback if url is already uc? id=...
    m = re.search(r"id=([A-Za-z0-9_-]+)", drive_url)
    return m.group(1) if m else drive_url

# robust_drive_download = Download a google drive file reliably , handling confirmation tokens and fallback cases
def robust_drive_download(file_id: str, out_path: str):
    session = requests.Session()
    base_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    r = session.get(base_url, stream=True, timeout=DOWNLOAD_TIMEOUT)

    # If Drive requires confirm token (large file / warning)
    if "confirm=" in r.text:
        token_match = re.findall(r"confirm=([0-9A-Za-z_-]+)", r.text)
        if token_match:
            token = token_match[0]
            download_url = f"https://drive.google.com/uc?export=download&id={file_id}&confirm={token}"
            r = session.get(download_url, stream=True, timeout=DOWNLOAD_TIMEOUT)

    # If still got HTML (preview or wrapper), try to extract a real download href
    content_type = r.headers.get("Content-Type", "")
    if content_type.startswith("text/html"):
        # try to find `/uc?export=download&` href inside returned HTML
        m = re.search(r'href="(/uc\?export=download[^"]+)"', r.text)
        if m:
            real = "https://drive.google.com" + m.group(1).replace("&amp;", "&")
            r = session.get(real, stream=True, timeout=DOWNLOAD_TIMEOUT)
        else:
            # fallback: try using gdown fuzzy (last resort)
            print("⚠ Could not find direct download in html; falling back to gdown fuzzy...")
            gdown.download(f"https://drive.google.com/uc?id={file_id}", out_path, quiet=False, fuzzy=True)
            return

    # Write bytes
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=4096):
            if chunk:
                f.write(chunk)

# is_pdf = Checks whether a downloaded file is actually a PDF by reading its header bytes
def is_pdf(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(5)
    return head.startswith(b"%PDF-")

# is_image = Detects whether the file is an image using imghdr
def is_image(path: str) -> bool:
    try:
        return imghdr.what(path) is not None
    except Exception:
        return False

# is_text_file = Checks whether the file is a plain UTF-8 text file
def is_text_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            sample = f.read(1024)
        sample.decode("utf-8")
        return True
    except Exception:
        return False

# ocr_with_openai_bytes = Sends image bytes to OpenAI Vision API and returns extracted text via OCR
def ocr_with_openai_bytes(image_bytes: bytes) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:image/png;base64,{b64}"
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract all readable text from this image. Preserve layout where possible."},
                    {"type": "image_url", "image_url": {"url": data_uri}}
                ]
            }
        ],
        # you may pass other params (temperature, max_tokens) if needed
    )
    # message content is available as .message.content
    out = resp.choices[0].message.content
    # ensure string
    return str(out)

# classify_document = Classifies a document into predefined categories using an LLM, returning strict JSON
def classify_document(text: str) -> dict:
    prompt = f"""
    You are a document classification expert. 
    Your task is to analyze the document text and classify it into one of the predefined categories.  

    You MUST return ONLY valid JSON in this format:

    {{
      "documentType": "",
      "documentName": "",
      "ownerName": ""
    }}

    ## Classification Rules

    1. **If the document does NOT clearly match any known category, return `"unknown"` for ALL fields.**

    2. Allowed **documentType** values (strict list):
       - "aadharCard"
       - "panCard"
       - "passport"
       - "taxReturn"
       - "idCard"
       - "resume"
       - "qnaDocument"
       - "theoryNotes"
       - "invoice"
       - "bankStatement"
       - "unknown"

    3. Identify **documentName** clearly:
       - Aadhaar → "Aadhaar Card"
       - PAN → "PAN Card"
       - Passport → "Indian Passport" (or country if clear)
       - Resume → "Resume / CV"
       - QnA → "Question-Answer Document"
       - Notes → "Theory Notes"
       - If unclear → "unknown"

    4. Extract **ownerName** ONLY if explicitly visible in the text  
       (e.g., “Name: John Doe”, “Holder: Maria Roy”).  
       If not found → `"ownerName": "unknown"`

    5. Do NOT hallucinate.  
       If uncertain, always choose `"unknown"`.

    ## Document Text:
    {text}
    """

    resp = client.responses.create(
        model="gpt-4.1",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt}
                ]
            }
        ],
    )


    if not resp.output_text:
        print("ERROR: LLM returned EMPTY output_text")
        return {
            "documentType": "unknown",
            "documentName": "unknown",
            "ownerName": "unknown"
        }

    cleaned = resp.output_text.strip()


    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "").strip()


    import json
    try:
        parsed = json.loads(cleaned)
        print("\n JSON PARSED SUCCESSFULLY\n")
        return parsed
    except Exception as e:
        print("\n JSON PARSE ERROR:")
        print(e)
        print("Returning fallback object...\n")
        return {
            "documentType": "unknown",
            "documentName": "unknown",
            "ownerName": "unknown"
        }

# extract_text_from_pdf_or_image = Detects file type and extracts text via OCR for images/PDFs or direct read for text files
def extract_text_from_pdf_or_image(filepath: str, drive_url: str) -> str:
    if is_image(filepath):
        print("File detected as IMAGE. Running OCR on the image file.")
        with open(filepath, "rb") as f:
            img_bytes = f.read()
        return ocr_with_openai_bytes(img_bytes)

    # 2) plain text file
    if is_text_file(filepath):
        print("File detected as plain TEXT. Reading directly.")
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    # 3) treat as PDF: but first ensure it's actually a PDF (some Drive links return HTML)
    if not is_pdf(filepath):
        # try one more robust download using gdown as fallback
        print("File doesn't start with PDF header. Attempting gdown fallback redownload...")
        gdown.download(drive_url, filepath, quiet=False, fuzzy=True)
        if not is_pdf(filepath):
            raise ValueError("File is not a valid PDF or image or text (download returned HTML or unsupported type).")

    # 4) Open PDF and OCR each page
    doc = fitz.open(filepath)
    all_pages_text = []
    for p in range(len(doc)):
        print(f"  → Rendering page {p+1}/{len(doc)} ...")
        pix = doc[p].get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        page_text = ocr_with_openai_bytes(img_bytes)
        all_pages_text.append(f"\n\n--- PAGE {p+1} ---\n\n{page_text}")
    return "".join(all_pages_text)

# extract_passport_fields = Extracts key passport fields (number, DOB, expiry) using an LLM returning JSON
def extract_passport_fields(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract passport fields from the text:
{text}

JSON schema:
{{
  "passportNumber": "",
  "dateOfBirth": "",
  "expiryDate": ""
}}
""")

# extract_aadhar_fields = Extracts Aadhaar fields (number, DOB, address) using an LLM returning JSON
def extract_aadhar_fields(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract Aadhaar card fields from the text:
{text}

JSON schema:
{{
  "aadharNumber": "",
  "dateOfBirth": "",
  "address": ""
}}
""")

# extract_tax_fields = Extracts tax-related fields from tax return documents using an LLM returning JSON
def extract_tax_fields(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract tax return fields from the text:
{text}

JSON schema:
{{
  "assesmentYear": "",
  "taxPayerName": "",
  "totalIncome": "",
  "taxPaid": "",
  "taxDue": ""
}}
""")

# extract_resume_fields = Extracts structured resume data such as skills, experience, projects using an LLM
def extract_resume_fields(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract structured resume information from:
{text}

JSON schema:
{{
  "fullName": "",
  "email": "",
  "phone": "",
  "address": "",
  "skills": [],
  "education": [
    {{
      "degree": "",
      "institute": "",
      "year": ""
    }}
  ],
  "experience": [
    {{
      "jobTitle": "",
      "company": "",
      "startDate": "",
      "endDate": "",
      "responsibilities": []
    }}
  ],
  "projects": [
    {{
      "name": "",
      "description": "",
      "techStack": []
    }}
  ],
  "certifications": []
}}
""")

# extract_theory_topics = Extracts topics, subtopics, definitions, formulas, and summary from theory notes
def extract_theory_topics(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract theory topics from the text:
{text}

JSON schema:
{{
  "mainTopics": [],
  "subTopics": [],
  "keyDefinitions": [],
  "importantFormulas": [],
  "summary": ""
}}
""")

# extract_qna_items = Extracts all questions and answers from Q&A-type documents using an LLM
def extract_qna_items(text: str):
    return call_json_llm(f"""
You MUST return ONLY valid JSON. No explanations.

Extract all questions and answers:
{text}

JSON schema:
{{
  "qnaList": [
    {{
      "question": "",
      "answer": ""
    }}
  ]
}}
""")

# call_json_llm = Sends a prompt to the LLM and forces the response into clean JSON, removing extra formatting
def call_json_llm(prompt: str) -> dict:
    resp = client.responses.create(
        model="gpt-4.1",
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]
    )

    raw = resp.output_text.strip()

    # Remove markdown fences, garbage, etc.
    cleaned = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(cleaned)
    except Exception as e:
        print("JSON parsing failed. Raw output was:\n", raw)
        raise e

# document_check = Main API endpoint: downloads files, extracts text, classifies documents, groups them by owner, and runs extraction pipelines
class DocumentRequest(BaseModel):
    urls: List[str]





@app.post("/document-check")
def document_check(req: DocumentRequest):

    extracted_docs = []
    grouped = {}
    final_output = []

    download_dir = "downloads"
    os.makedirs(download_dir, exist_ok=True)

    # --------------------------------------
    #   DOWNLOAD → OCR → CLASSIFY
    # --------------------------------------
    for i, link in enumerate(req.urls, start=1):
        try:
            print(f"\n=== FILE {i} ===")
            file_id = extract_file_id(link)

            pdf_path = os.path.join(download_dir, f"file_{i}.pdf")
            drive_uc_url = f"https://drive.google.com/uc?export=download&id={file_id}"

            print("Downloading...")
            robust_drive_download(file_id, pdf_path)

            print("Extracting text...")
            extracted = extract_text_from_pdf_or_image(pdf_path, drive_uc_url)

            print("Classifying document...")
            info = classify_document(extracted)

            extracted_docs.append({
                "documentType": info["documentType"],
                "documentName": info["documentName"],
                "ownerName": info["ownerName"],
                "rawText": extracted
            })

        except Exception as e:
            print(f" Skipped file {i}: {str(e)}")
            continue

    # --------------------------------------
    #   GROUP BY OWNER
    # --------------------------------------
    for d in extracted_docs:
        owner = d["ownerName"]
        grouped.setdefault(owner, []).append(d)

    # --------------------------------------
    #   INNER EXTRACTION PIPELINES
    # --------------------------------------
    for owner, docs in grouped.items():
        owner_docs = []

        for d in docs:
            text = d["rawText"].replace("```", "").strip()
            dtype = d["documentType"]

            # ORIGINAL FLOW — NO CHANGES
            if dtype == "passport":
                data = extract_passport_fields(text)
            elif dtype == "idCard":
                data = extract_aadhar_fields(text)
            elif dtype == "taxReturn":
                data = extract_tax_fields(text)
            elif dtype == "resume":
                data = extract_resume_fields(text)
            elif dtype == "theoryNotes":
                data = extract_theory_topics(text)
            elif dtype == "qnaDocuments":
                data = extract_qna_items(text)
            elif dtype == "invoice":
                data = extract_tax_fields(text)
            elif dtype == "bankStatement":
                data = extract_resume_fields(text)
            elif dtype == "aadharCard":
                data = extract_aadhar_fields(text)
            elif dtype == "panCard":
                data = extract_aadhar_fields(text)
            else:
                data = {}

            owner_docs.append({
                "documentType": dtype,
                "documentName": d["documentName"],
                "ownerName": owner,
                "data": data
            })

        final_output.append({
            "ownerName": owner,
            "documents": owner_docs
        })

    return final_output