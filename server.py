import os
from typing import Dict, Tuple

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

import google.generativeai as genai


GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-pro")
API_KEY = os.environ.get("GEMINI_API_KEY")

app = FastAPI(title="StarGrader API")

# Allow same-origin plus local dev
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


def ensure_gemini_configured() -> None:
	if not API_KEY:
		raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not set")
	genai.configure(api_key=API_KEY)


def build_inline_part(mime_type: str, data: bytes) -> Dict:
	return {"mime_type": mime_type, "data": data}


async def gemini_ocr(file_bytes: bytes, mime_type: str) -> str:
	ensure_gemini_configured()
	model = genai.GenerativeModel(GEMINI_MODEL)
	prompt = (
		"Perform OCR on the provided document/image and return ONLY the extracted plain text. "
		"Preserve line breaks where appropriate."
	)
	resp = model.generate_content([build_inline_part(mime_type, file_bytes), prompt])
	text = getattr(resp, "text", "").strip()
	if not text:
		raise HTTPException(status_code=502, detail="OCR failed to return text")
	return text


async def extract_variables_with_gemini(ocr_text: str) -> Dict[str, int]:
	ensure_gemini_configured()
	model = genai.GenerativeModel(GEMINI_MODEL)
	resp = model.generate_content(
		[
			"From the text below, extract integer values for keys C, L, and O. If a key is missing, return 0. Return ONLY JSON.",
			ocr_text,
		],
		generation_config=genai.GenerationConfig(
			response_mime_type="application/json",
			response_schema={
				"type": "object",
				"properties": {
					"C": {"type": "integer"},
					"L": {"type": "integer"},
					"O": {"type": "integer"},
				},
				"required": ["C", "L", "O"],
				"additionalProperties": False,
			},
		),
	)
	parsed = getattr(resp, "parsed", None)
	if not isinstance(parsed, dict):
		raise HTTPException(status_code=502, detail="Extraction failed to return JSON")
	# Ensure ints
	return {
		"C": int(parsed.get("C", 0)),
		"L": int(parsed.get("L", 0)),
		"O": int(parsed.get("O", 0)),
	}


def run_equation_and_adjust(values: Dict[str, int]) -> Tuple[Dict[str, int], str, int]:
	c, l, o = values.get("C", 0), values.get("L", 0), values.get("O", 0)
	leading_key, leading_val = min({"C": c, "L": l, "O": o}.items(), key=lambda kv: kv[1])
	adjusted = {"C": c, "L": l, "O": o}
	for k in adjusted:
		if adjusted[k] - leading_val > 1:
			adjusted[k] = leading_val + 1
	# Example score; customize as needed
	score = adjusted["C"] + adjusted["L"] + adjusted["O"]
	return adjusted, leading_key, score


async def generate_feedback(values: Dict[str, int], adjusted: Dict[str, int], leading: str, score: int) -> str:
	ensure_gemini_configured()
	model = genai.GenerativeModel(GEMINI_MODEL)
	prompt = (
		f"Given original values {values}, adjusted values {adjusted}, leading factor {leading}, "
		f"and total score {score}, provide concise, constructive feedback (3-5 bullets) and one next step."
	)
	resp = model.generate_content(prompt)
	return getattr(resp, "text", "").strip()


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
	if not file:
		raise HTTPException(status_code=400, detail="No file uploaded")
	file_bytes = await file.read()
	if not file_bytes:
		raise HTTPException(status_code=400, detail="Empty file")
	mime = file.content_type or "application/octet-stream"
	ocr_text = await gemini_ocr(file_bytes, mime)
	values = await extract_variables_with_gemini(ocr_text)
	adjusted, leading, score = run_equation_and_adjust(values)
	feedback = await generate_feedback(values, adjusted, leading, score)
	return JSONResponse(
		{
			"ocr_text": ocr_text,
			"values": values,
			"adjusted": adjusted,
			"leading": leading,
			"score": score,
			"feedback": feedback,
		}
	)


@app.get("/")
async def root():
	index_path = os.path.join(os.path.dirname(__file__), "index.html")
	if not os.path.exists(index_path):
		raise HTTPException(status_code=404, detail="index.html not found")
	return FileResponse(index_path)