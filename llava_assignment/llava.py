import os
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
REVISION = "a272c74"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "imgs" / "xai506_example_image.jpg"
MAX_NEW_TOKENS = 400

def choose_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def choose_dtype(device: str):
    return torch.float16 if device == "cuda" else torch.float32

def load_model_and_processor():
    device = choose_device()
    dtype = choose_dtype(device)

    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_ID}")
    print(f"Revision: {REVISION}")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=REVISION
    )

    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
    ).to(device)

    model.eval()
    return model, processor, device

def build_prompt(user_question: str) -> str:
    return f"USER: <image>\n{user_question}\nASSISTANT:"

def ask_question_about_image(model, processor, device: str, image_path: str, question: str):
    image = Image.open(image_path).convert("RGB")
    prompt = build_prompt(question)

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    decoded = processor.batch_decode(
        output,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    if "ASSISTANT:" in decoded:
        answer = decoded.split("ASSISTANT:")[-1].strip()
    else:
        answer = decoded.strip()

    return answer

def main():
    if not IMAGE_PATH.exists():
        print(f"Image not found: {IMAGE_PATH}")
        return

    question = input("질문을 입력하세요: ").strip()
    if not question:
        print("질문이 비어 있습니다.")
        return

    model, processor, device = load_model_and_processor()
    answer = ask_question_about_image(model, processor, device, str(IMAGE_PATH), question)

    print("\n=== 모델 답변 ===")
    print(answer)

if __name__ == "__main__":
    main()
