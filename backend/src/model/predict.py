from transformers import VisionEncoderDecoderModel, TrOCRProcessor
import torch

pretrained_model = "DunnBC22/trocr-base-handwritten-OCR-handwriting_recognition_v2"

processor = TrOCRProcessor.from_pretrained(pretrained_model)
model = VisionEncoderDecoderModel.from_pretrained(pretrained_model)
model.eval()

def classify_digit(img):
    pixel_values = processor(images=img, return_tensors="pt").pixel_values
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()
