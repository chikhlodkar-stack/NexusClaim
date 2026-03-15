import cv2
from ultralytics import YOLO
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import torch

class DamageAnalyzer:
    def __init__(self):
        # Load YOLO for part detection & segmentation
        self.yolo_model = YOLO('yolov8n-seg.pt') # Use a fine-tuned weights file in production
        
        # Load Vision Transformer for severity classification
        self.vit_processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        self.vit_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')

    def process_image(self, image_path):
        # 1. Object Detection & Segmentation (YOLO)
        results = self.yolo_model(image_path)
        detected_parts = [self.yolo_model.names[int(c)] for c in results[0].boxes.cls]

        # 2. Severity Classification (ViT)
        image = Image.open(image_path).convert("RGB")
        inputs = self.vit_processor(images=image, return_tensors="pt")
        outputs = self.vit_model(**inputs)
        severity_idx = outputs.logits.argmax(-1).item()
        severity = self.vit_model.config.id2label[severity_idx] # Map to "Minor", "Total Loss" etc.

        return {
            "damaged_parts_detected": detected_parts,
            "damage_severity": severity
        }