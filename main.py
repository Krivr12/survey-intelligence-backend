import os
import json
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env file")

# 2. Configure Gemini AI
genai.configure(api_key=API_KEY)
# We use 'gemini-1.5-flash' for speed and large context window
model = genai.GenerativeModel('gemini-flash-latest')

app = FastAPI(
    title="Survey Intelligence Processor",
    description="Phase 1: AI Analysis Backend",
    version="1.1.0"
)

# --- Data Models ---

class SurveyResponse(BaseModel):
    respondent_id: str
    rating: int
    comment: Optional[str] = None

class SurveyBatchRequest(BaseModel):
    survey_id: str
    responses: List[SurveyResponse]

class Theme(BaseModel):
    topic: str
    sentiment: str  # Positive, Negative, Neutral
    summary: str

class AIAnalysisResult(BaseModel):
    survey_id: str
    total_responses: int
    nps_score: float
    # AI Generated Fields
    executive_summary: str
    top_themes: List[Theme]

# --- Helper Logic ---

def calculate_nps(ratings: List[int]) -> float:
    """Calculates Net Promoter Score (Standard Formula)"""
    if not ratings:
        return 0.0
    promoters = len([r for r in ratings if r >= 9]) # Usually 9-10 on 10 scale. Mapping 5-star: 5=Promoter
    detractors = len([r for r in ratings if r <= 3]) # Mapping 5-star: 1-3=Detractor
    # Note: If input is 1-5 stars, we treat 5 as Promoter, 4 as Passive, 1-3 Detractor
    
    # Adjust logic for 5-star scale
    promoters = len([r for r in ratings if r == 5])
    detractors = len([r for r in ratings if r <= 3])
    
    return round(((promoters - detractors) / len(ratings)) * 100, 1)

def generate_ai_insight(comments: List[str]) -> dict:
    """Sends text data to Gemini and expects a JSON response."""
    if not comments:
        return {"summary": "No text data provided.", "themes": []}

    # The Prompt Engineering (The "Ghost" in the Machine)
    prompt = f"""
    Act as a Senior Data Analyst. Analyze the following customer feedback comments.
    
    Task:
    1. Write a 2-sentence Executive Summary of the overall sentiment.
    2. Identify the top 3 recurring themes/categories.
    3. For each theme, determine the sentiment (Positive/Negative/Neutral).
    
    Output strictly in this JSON format (no markdown code blocks):
    {{
      "executive_summary": "...",
      "themes": [
        {{ "topic": "...", "sentiment": "...", "summary": "..." }}
      ]
    }}

    Feedback Data:
    {json.dumps(comments)}
    """

    try:
        response = model.generate_content(prompt)
        # Clean up if the model adds markdown formatting like ```json ... ```
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(clean_text)
    except Exception as e:
        print(f"AI Error: {e}")
        return {
            "executive_summary": "Error generating AI summary.",
            "themes": []
        }

# --- Endpoints ---

@app.post("/analyze", response_model=AIAnalysisResult)
async def analyze_survey(batch: SurveyBatchRequest):
    # 1. Extract Data
    ratings = [r.rating for r in batch.responses]
    comments = [r.comment for r in batch.responses if r.comment]

    # 2. Math (Quantitative)
    nps = calculate_nps(ratings)

    # 3. AI (Qualitative) - This is the slow part!
    # In a real production app, we would background this task (Celery/Redis).
    # For Phase 1 prototype, we await it directly.
    ai_result = generate_ai_insight(comments)

    return {
        "survey_id": batch.survey_id,
        "total_responses": len(batch.responses),
        "nps_score": nps,
        "executive_summary": ai_result.get("executive_summary", "No summary"),
        "top_themes": ai_result.get("themes", [])
    }