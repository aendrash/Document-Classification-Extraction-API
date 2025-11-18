📄 Document Classification & Extraction API

A FastAPI-based backend for downloading documents from Google Drive links, extracting text (OCR + PDF + text), classifying document types using OpenAI, and extracting structured fields.

This API runs locally and is tested using Postman.

🚀 Features

✔ Download files from Google Drive using file links

✔ Automatic file-type detection (PDF, Image, Text)

✔ OCR support using OpenAI Vision

✔ Document classification (Aadhaar, PAN, Passport, Resume, Notes, QnA, etc.)

✔ Structured extraction for each document type

✔ Grouping of documents by ownerName

✔ Clean JSON output suitable for ML pipelines

📦 Tech Stack
Component	Usage
FastAPI	API backend
OpenAI API (GPT-4.1 / gpt-4o-mini)	OCR + Classification + Extraction
PyMuPDF (fitz)	PDF rendering + OCR
gdown	Google Drive fallback downloader
Python 3.10+	Runtime
🛠 Installation
1. Clone the project
git clone <your-repo-url>
cd <project-folder>

2. Create virtual environment
python -m venv venv

3. Activate environment

Windows

venv\Scripts\activate

4. Install dependencies
pip install -r requirements.txt


(If you do not have a requirements.txt, here is a basic one:)

fastapi
uvicorn
python-dotenv
openai
pydantic
PyMuPDF
gdown
requests

🔑 Environment Variables

Create a .env file:

OPENAI_API_KEY=your_api_key_here

▶ Running the Server

Start FastAPI locally:

uvicorn main:app --reload --port 8000


If your file is named something else (e.g., rough.py):

uvicorn rough:app --reload --port 8000


Server runs at:

http://127.0.0.1:8000

📡 Using the API (Postman / Thunder Client)
Endpoint

POST /document-check

Body (JSON)

Example:

{
  "urls": [
    "https://drive.google.com/file/d/1xyz123456/view?usp=drive_link",
    "https://drive.google.com/file/d/1abc987654/view?usp=drive_link"
  ]
}

Response (Sample)
[
  {
    "ownerName": "John Doe",
    "documents": [
      {
        "documentType": "passport",
        "documentName": "Indian Passport",
        "ownerName": "John Doe",
        "data": {
          "passportNumber": "XXXXXXX",
          "dateOfBirth": "1995-05-12",
          "expiryDate": "2030-05-11"
        }
      },
      {
        "documentType": "resume",
        "documentName": "Resume / CV",
        "ownerName": "John Doe",
        "data": {
          "fullName": "John Doe",
          "email": "john@example.com",
          "skills": ["Python", "ML"]
        }
      }
    ]
  }
]

📁 Supported Document Types
Document	Key Fields Extracted
Aadhaar Card	Aadhaar number, DOB, Address
PAN Card	Pan number (via Aadhaar extractor in your logic)
Passport	Passport number, DOB, Expiry
Tax Return	AY, Income, Tax Due
Resume	Skills, Education, Experience, Projects
Theory Notes	Topics, Subtopics, Definitions
QnA Documents	Question–Answer pairs
Invoice / Bank Statement	Custom extraction (uses fallback extractors)
Images / Scanned Docs	Full OCR
🧠 How It Works (Pipeline)

Receive a list of Google Drive URLs

Extract the file ID

Download file using robust_drive_download()

Detect file type → PDF / Image / Text

OCR using OpenAI Vision if needed

Classify document using LLM

Extract fields based on document type

Group documents by owner

Return cleaned JSON response

🧪 Testing & Debugging Tips

Use Postman or Thunder Client

For Drive links, ensure file is shared publicly / anyone with link

If PDF fails, the system automatically switches to gdown fuzzy mode

Print statements appear in terminal for debugging

📌 Notes

OCR accuracy depends on scan quality

Classification logic is strict and returns "unknown" if unclear

Modify document extractors in code as needed

Adjust MODEL = "gpt-4o-mini" depending on speed/price/quality

🤝 Contribution

Feel free to modify the extractors, add new document types, or improve OCR performance.

🧑‍💻 Author

Aendra Shukla – AI/ML Engineer
(Lucknow, India)