from fastapi import FastAPI, UploadFile, File
from src.cv.damage_analyzer import DamageAnalyzer
from src.nlp.doc_processor import DocumentProcessor
from src.gnn.fraud_detector import FraudDetector
import openai
import os

app = FastAPI(title="NexusClaim API")

cv_module = DamageAnalyzer()
nlp_module = DocumentProcessor()
gnn_module = FraudDetector()

@app.post("/process-claim/")
async def process_claim(car_image: UploadFile = File(...), document_image: UploadFile = File(...)):
    # 1. Save uploaded files temporarily
    car_path = f"data/{car_image.filename}"
    doc_path = f"data/{document_image.filename}"
    with open(car_path, "wb") as f: f.write(await car_image.read())
    with open(doc_path, "wb") as f: f.write(await document_image.read())

    # 2. Run Modules
    cv_results = cv_module.process_image(car_path)
    ocr_text = nlp_module.run_ocr(doc_path)
    entities = nlp_module.extract_entities(ocr_text)
    
    # Mock Graph data representing [Claimant, Mechanic]
    fraud_result = gnn_module.check_fraud(node_features=[[1,0,0], [0,1,0]], edge_index=[[0,1], [1,0]])

    # 3. GenAI Synthesis (The LLM Layer)
    prompt = f"""
    You are an expert Auto Insurance Adjuster AI. Analyze this structured data:
    Damage Detected: {cv_results}
    Document Extracted Entities: {entities}
    Fraud Ring Risk: {fraud_result}
    
    Write a brief summary and final recommendation (Approve, Review, or Reject).
    """
    
    # Ensure you have your OPENAI_API_KEY in environment variables
    openai.api_key = os.getenv("OPENAI_API_KEY", "your-key-here")
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {
        "status": "success",
        "cv_analysis": cv_results,
        "extracted_entities": entities,
        "fraud_check": fraud_result,
        "genai_summary": response.choices[0].message.content
    }