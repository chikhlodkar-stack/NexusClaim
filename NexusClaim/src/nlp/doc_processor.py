from paddleocr import PaddleOCR
import spacy
from transformers import LongformerTokenizer, LongformerModel
import torch

class DocumentProcessor:
    def __init__(self):
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        self.nlp = spacy.load("en_core_web_sm")
        self.tokenizer = LongformerTokenizer.from_pretrained("allenai/longformer-base-4096")
        self.longformer = LongformerModel.from_pretrained("allenai/longformer-base-4096")

    def run_ocr(self, image_path):
        result = self.ocr.ocr(image_path, cls=True)
        extracted_text = " ".join([line[1][0] for res in result for line in res])
        return extracted_text

    def extract_entities(self, text):
        doc = self.nlp(text)
        entities = {ent.label_: ent.text for ent in doc.ents}
        return entities

    def analyze_policy_causality(self, policy_text, claim_description):
        # Use Longformer to process long policy docs and find semantic embeddings
        # Compare claim_description embedding with policy_text embedding 
        # (Mocked logic for brevity)
        inputs = self.tokenizer(policy_text, return_tensors="pt", max_length=4096, truncation=True)
        outputs = self.longformer(**inputs)
        return {"policy_analyzed": True, "coverage_confidence": 0.89}