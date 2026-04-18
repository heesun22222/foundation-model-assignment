# Foundation Model Assignment

## Project Overview
This repository contains three foundation model assignments for image understanding tasks:

- `dino_assignment`: Grounding DINO for zero-shot object detection
- `llava_assignment`: LLaVA for vision-language question answering
- `sam_assignment`: Segment Anything Model (SAM) for point-based image segmentation

These assignments were prepared for GitHub link submission and include:
- Installation guide
- Brief explanation of each code
- Input, output, and example results
- Three foundation model codes

## Repository Structure
- `dino_assignment/`: Grounding DINO script and output image
- `llava_assignment/`: LLaVA script
- `sam_assignment/`: SAM notebook and output images
- `imgs/`: Shared input images for the assignments

## Installation Guide

### Recommended Environment
- Python 3.10+
- Jupyter Notebook or JupyterLab
- CUDA-enabled GPU recommended for faster inference

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Notes
- The first run may take additional time because pretrained model weights are downloaded from Hugging Face.
- A GPU environment is recommended for faster inference, but the code can also run on CPU.
- Please keep the folder structure unchanged because the scripts use relative paths.

## 1. Grounding DINO Assignment

### File
- `dino_assignment/dino.py`

### Model
- Model name: `IDEA-Research/grounding-dino-base`
- Task: Zero-shot object detection

### Brief Code Explanation
This script detects target objects in an image using a text prompt.

Main code flow:
- Import `torch`, `PIL`, and `transformers`
- Set model ID, image path, text prompt, and detection thresholds
- Load the Grounding DINO processor and model
- Run zero-shot object detection
- Print labels, scores, and bounding boxes
- Draw boxes on the image and save the result

Key functions:
- `load_model(model_id, device)`: loads the processor and model
- `detect_one_image(...)`: runs zero-shot object detection on one image
- `draw_boxes(image, results)`: visualizes bounding boxes and labels

### Input
- Image file
- Text prompt

Current example:
- Image: `imgs/xai506_example_image.jpg`
- Prompt: `human.`

### Output
- Detected labels
- Confidence scores
- Bounding box coordinates
- Annotated image with red boxes

Saved result:
- `dino_assignment/outputs/detected_xai506_example_image.jpg`

### Example Output

```text
Detected objects:
  - label: human, score: 0.xxx, box: [x1, y1, x2, y2]
```

### Example Result
The model detects the target object from the image and highlights it with red bounding boxes and confidence scores.

### Run

```bash
python dino_assignment/dino.py
```

## 2. LLaVA Assignment

### File
- `llava_assignment/llava.py`

### Model
- Model name: `llava-hf/llava-1.5-7b-hf`
- Revision: `a272c74`
- Task: Vision-language question answering

### Brief Code Explanation
This script uses a vision-language model to analyze an image and answer a user question in natural language.

Main code flow:
- Import `torch`, `PIL`, and `transformers`
- Set model ID, image path, and generation length
- Load the LLaVA processor and model
- Build a multimodal prompt with image and question
- Run inference and decode the answer
- Print the final response in the terminal

Key functions:
- `choose_device()`: selects CUDA or CPU
- `choose_dtype(device)`: selects appropriate tensor dtype
- `load_model_and_processor()`: loads the LLaVA model and processor
- `build_prompt(user_question)`: creates the multimodal prompt
- `ask_question_about_image(...)`: runs inference and returns the answer

### Input
- Image file
- Natural language question entered by the user

Current example:
- Image: `imgs/xai506_example_image.jpg`
- Question: user input in terminal

### Output
- Generated natural language answer printed in terminal

### Example Output

```text
=== 모델 답변 ===
<generated answer about the image>
```

### Example Result
The model analyzes the image and generates a text answer based on the user's question.
The answer is printed directly in the terminal.

### Run

```bash
python llava_assignment/llava.py
```

## 3. SAM Assignment

### File
- `sam_assignment/sam.ipynb`

### Model
- Model name: `facebook/sam-vit-base`
- Task: Point-based image segmentation

### Brief Code Explanation
This notebook uses SAM to segment an object or region in an image using user-provided point prompts.

Main code flow:
- Import `torch`, `numpy`, `PIL`, `matplotlib` and `transformers` 
- Load the image in the notebook
- Select prompt points on the image
- Load the SAM processor and model
- Run segmentation using point prompts
- Choose the best mask and save the results

### Input
- Image file
- User-selected points in the notebook

Current example:
- Image: `imgs/xai506_example_image.jpg`
- Prompt type: foreground / background points

Label meaning:
- `1`: foreground point
- `0`: background point

### Output
- Binary segmentation mask
- Overlay image
- Saved result files

Generated files:
- `sam_assignment/outputs/xai506_example_image_mask.png`
- `sam_assignment/outputs/xai506_example_image_overlay.png`

### Example Result
SAM predicts a segmentation region from point prompts and generates a binary mask and overlay visualization.

### Run

```bash
jupyter notebook
```

Then open:

```text
sam_assignment/sam.ipynb
```

## Submission Note
This repository was prepared for the GitHub link submission of the midterm assignment.
It includes the installation guide, explanation of each code file, expected inputs and outputs, and three foundation model implementations as required.
