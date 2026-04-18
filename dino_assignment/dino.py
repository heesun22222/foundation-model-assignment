import os
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


MODEL_ID = "IDEA-Research/grounding-dino-base"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 입력 이미지 1장
IMAGE_PATH = PROJECT_ROOT / "imgs" / "xai506_example_image.jpg"

# 결과 저장 폴더
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# 탐지할 텍스트 프롬프트
# Grounding DINO는 소문자 + 마침표 형태 
TEXT_PROMPT = "human."

# threshold
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

# 디바이스
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id: str, device: str):
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model

def draw_boxes(image: Image.Image, results):
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    boxes = results["boxes"]
    scores = results["scores"]
    labels = results["labels"]

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        score_val = float(score)
        label_text = f"{label}: {score_val:.2f}"

        # bounding box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

        # 텍스트 배경
        text_bbox = draw.textbbox((x1, y1), label_text, font=font)
        draw.rectangle(text_bbox, fill="red")

        # 텍스트
        draw.text((x1, y1), label_text, fill="white", font=font)

    return image

def detect_one_image(image_path: str, processor, model, device: str):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        text=TEXT_PROMPT,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # PIL image.size = (width, height)
    # target_sizes는 (height, width)
    target_sizes = torch.tensor([image.size[::-1]], device=device)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        target_sizes=target_sizes
    )[0]

    return image, results

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not IMAGE_PATH.exists():
        print(f"Image not found: {IMAGE_PATH}")
        return

    print(f"Using device: {DEVICE}")
    print(f"Loading model: {MODEL_ID}")
    print(f"Input image: {IMAGE_PATH}")
    print(f"Text prompt: {TEXT_PROMPT}")

    processor, model = load_model(MODEL_ID, DEVICE)

    try:
        image, results = detect_one_image(str(IMAGE_PATH), processor, model, DEVICE)

        print("\nDetected objects:")
        if len(results["boxes"]) == 0:
            print("  No objects found.")
        else:
            for label, score, box in zip(results["labels"], results["scores"], results["boxes"]):
                print(
                    f"  - label: {label}, "
                    f"score: {float(score):.3f}, "
                    f"box: {[round(float(x), 1) for x in box.tolist()]}"
                )

        output_image = image.copy()
        output_image = draw_boxes(output_image, results)

        image_name = IMAGE_PATH.name
        output_path = OUTPUT_DIR / f"detected_{image_name}"
        output_image.save(output_path)

        print(f"\nSaved result to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
