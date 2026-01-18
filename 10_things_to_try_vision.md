# Hugging Face Vision Transformers: A Comprehensive Course

**Total Course Time**: ~25 hours (10 notebooks × ~2.5 hours each)

**Target Audience**: ML practitioners who have completed the NLP Transformers course (or equivalent)

**Prerequisites**: Familiarity with Hugging Face pipelines, basic understanding of transformers, Python experience

**What You'll Build**: By the end of this course, you'll understand how vision transformers work, be able to use Hugging Face pipelines for common computer vision tasks, and have the skills to build multimodal applications that combine vision and language.

---

## Development Progress

> **For course developers**: This section tracks notebook development status. Update after each build session.

| # | Notebook | Status | File | Last Updated |
|---|----------|--------|------|--------------|
| 1 | Image Classification | `COMPLETE` | `01-image-classification.ipynb` | 2026-01-17 |
| 2 | Object Detection | `COMPLETE` | `02-object-detection.ipynb` | 2026-01-17 |
| 3 | Image Segmentation | `COMPLETE` | `03-image-segmentation.ipynb` | 2026-01-17 |
| 4 | Image Captioning | `COMPLETE` | `04-image-captioning.ipynb` | 2026-01-17 |
| 5 | Image Generation | `COMPLETE` | `05-image-generation.ipynb` | 2026-01-17 |
| 6 | Zero-Shot Image Classification | `COMPLETE` | `06-zero-shot-image-classification.ipynb` | 2026-01-17 |
| 7 | Visual Question Answering | `COMPLETE` | `07-visual-question-answering.ipynb` | 2026-01-17 |
| 8 | Image Embeddings | `COMPLETE` | `08-image-embeddings.ipynb` | 2026-01-17 |
| 9 | Document Understanding | `COMPLETE` | `09-document-understanding.ipynb` | 2026-01-17 |
| 10 | Vision Pipeline Internals | `COMPLETE` | `10-vision-pipeline-internals.ipynb` | 2026-01-17 |

**Status Key**: `NOT_STARTED` | `IN_PROGRESS` | `COMPLETE` | `NEEDS_REVIEW`

### Development Notes

_Use this section to track decisions, blockers, or notes for future sessions._

- **COURSE COMPLETE**: All 10 notebooks have been built!
- **Detailed plan file**: `~/.claude/plans/vision-transformers-course.md`
- **Notes**: Plan file contains notebook-specific specs (learning objectives, concepts, exercises, models to use)

**Session 1 (2026-01-17)**: Completed notebooks 1-2
- Both follow full template: Header, Conceptual Foundation, Basic Implementation, Intermediate Exploration, Advanced Topics, Mini-Project, Wrap-Up with Solutions
- Used Wikipedia Commons images for samples (free, no auth required)
- Included model comparisons (ViT vs ConvNeXt vs ResNet for classification, DETR vs YOLOS for detection)
- Mini-projects: Multi-Label Product Classifier (NB1), Retail Shelf Analyzer (NB2)

**Session 2 (2026-01-17)**: Completed notebooks 3-4
- Notebook 3 (Image Segmentation): Covers semantic/instance/panoptic segmentation, MaskFormer and Mask2Former comparison, mask operations (union, intersection, IoU), SegmentationFilter utility class. Mini-project: Background Remover Tool with transparent/solid/blur modes.
- Notebook 4 (Image Captioning): Covers BLIP and GIT models, conditional captioning with prompts, generation parameters (beam search, sampling), caption evaluation metrics (BLEU), CaptionAnalyzer utility. Mini-project: Accessibility Image Describer with brief/standard/detailed verbosity levels.
- Continued using Wikipedia Commons images for consistency
- Both notebooks include connection to NLP course parallels (QA for segmentation, Summarization for captioning)

**Session 3 (2026-01-17)**: Completed notebooks 5-6
- Notebook 5 (Image Generation): Covers Stable Diffusion with diffusers library, diffusion process concepts (forward/reverse), guidance scale effects, negative prompt engineering, scheduler comparison (DDPM, DDIM, DPM++, Euler), img2img pipeline for style transfer, GPU memory management tips. Mini-project: ConceptArtGenerator with style presets (realistic, anime, oil painting, etc.) and quality levels (sketch, refined, final).
- Notebook 6 (Zero-Shot Image Classification): Covers CLIP architecture and contrastive learning, zero-shot classification pipeline, prompt engineering for images ("a photo of a {}"), model comparison (ViT-B/32 vs ViT-L/14), hierarchical classification (coarse to fine), raw CLIP embeddings and similarity computation. Mini-project: ContentModerator system with configurable policy categories, thresholds, and violation reports.
- Both notebooks include connection to NLP course parallels (Text Generation for image generation, Zero-Shot Classification for CLIP)
- Continued Wikipedia Commons images; added GPU/CPU handling and memory optimization tips

**Session 4 (2026-01-17)**: Completed notebooks 7-8
- Notebook 7 (Visual Question Answering): Covers VQA task formulation and architecture, BLIP-VQA and ViLT model comparison, question types (counting, color, spatial, yes/no, reasoning), confidence interpretation, question chaining for deeper understanding, attention visualization, QuestionDifficultyEstimator class. Mini-project: InteractiveImageExplorer with conversation tracking, follow-up question suggestions, and automatic exploration mode.
- Notebook 8 (Image Embeddings): Covers ViT vs CLIP embedding extraction, cosine similarity computation, similarity matrix visualization, cross-modal search (text-to-image with CLIP), DuplicateDetector with threshold tuning, robustness to image transformations (resize, crop, color). Mini-project: VisualProductSearch engine with image search, text search, and similar product recommendations.
- Both notebooks include connection to NLP course parallels (Translation for VQA, Embeddings for image embeddings)
- Comprehensive embedding comparison showing when to use ViT (visual similarity) vs CLIP (semantic similarity)

**Session 5 (2026-01-17)**: Completed notebooks 9-10 - **COURSE COMPLETE!**
- Notebook 9 (Document Understanding): Covers Document AI concepts (OCR + layout + semantics), LayoutLM architecture with 2D position embeddings, Donut OCR-free approach comparison, document-question-answering pipeline, handling different document types (invoices, receipts, forms), table understanding challenges, SmartDocumentProcessor class, FormFieldExtractor with confidence thresholds. Mini-project: InvoiceParser with structured extraction (metadata, vendor, customer, line items, totals) and JSON export.
- Notebook 10 (Vision Pipeline Internals - Capstone): Covers three-stage pipeline (preprocess, infer, postprocess), manual image preprocessing from scratch, ImageProcessor configuration, attention map extraction and visualization, multi-head and multi-layer attention analysis, batch processing for efficiency (significant speedup demonstrated), FP16 optimization, dynamic quantization concepts, production-ready CustomVisionPipeline class with logging, error handling, and statistics. Completes the course with connections to all previous notebooks.
- Both notebooks include comprehensive solutions for all exercises
- Course completion summary and next steps guidance included in final notebook

---

## Course Philosophy

This course is designed as a **second course** following the NLP Transformers course. It assumes you're comfortable with:

- The pipeline abstraction (tokenization → inference → post-processing)
- Basic transformer concepts (attention, embeddings)
- PyTorch fundamentals (tensors, no_grad, softmax)

We'll build on these foundations while introducing vision-specific concepts like image preprocessing, spatial representations, and multimodal architectures.

---

## Prerequisites

Before starting this course, ensure you have:

- [ ] Completed the NLP Transformers course (or equivalent experience)
- [ ] Python 3.9+ installed
- [ ] The following packages installed:
  ```bash
  pip install transformers torch torchvision timm pillow accelerate
  pip install diffusers  # For image generation notebook
  ```
- [ ] ~15GB of free disk space for model downloads
- [ ] (Recommended) A GPU with at least 8GB VRAM, or use Google Colab

### Hardware Considerations

Vision models are generally larger and more computationally intensive than NLP models:

| Task | Typical Model Size | GPU Memory Needed |
|------|-------------------|-------------------|
| Image Classification | 300MB - 1GB | 4-6GB |
| Object Detection | 150MB - 500MB | 4-8GB |
| Segmentation | 300MB - 1GB | 6-10GB |
| Image Generation | 2-5GB | 8-16GB |

**No GPU?** All notebooks include CPU-compatible options and Colab badges.

---

## How to Use This Course

### Learning Path

The notebooks are designed to be completed **in order**. Each notebook builds on concepts from previous ones:

```
Notebooks 1-3: Foundation (Vision Basics)
├── 1. Image Classification → Core vision pipeline, ViT architecture
├── 2. Object Detection → Spatial predictions, bounding boxes, DETR
└── 3. Image Segmentation → Pixel-level understanding, masks

Notebooks 4-5: Generation & Captioning
├── 4. Image Captioning → Vision-language models, BLIP
└── 5. Image Generation → Diffusion models, text-to-image

Notebooks 6-7: Multimodal Intelligence
├── 6. Zero-Shot Image Classification → CLIP, contrastive learning
└── 7. Visual Question Answering → Vision + language reasoning

Notebooks 8-9: Analysis & Specialized Tasks
├── 8. Image Embeddings & Similarity → Vector search, retrieval
└── 9. Document Understanding → OCR + layout, LayoutLM

Notebook 10: Capstone
└── 10. Vision Pipeline Internals → Preprocessing to postprocessing
```

### Comparison to NLP Course

| NLP Course | Vision Course | Connection |
|------------|---------------|------------|
| Fill-Mask | Image Classification | Foundational pipeline concept |
| NER (token classification) | Object Detection | Localization tasks |
| Question Answering | Image Segmentation | Position-based extraction |
| Summarization | Image Captioning | Encoder-decoder generation |
| Text Generation | Image Generation | Creative generation |
| Zero-Shot Classification | Zero-Shot Image Classification | Same concept, different modality |
| Translation | Visual QA | Cross-domain transformation |
| Embeddings | Image Embeddings | Vector representations |
| Sentiment Models | Document Understanding | Comparing model approaches |
| Pipeline Internals | Vision Pipeline Internals | Under the hood |

### Time Estimates

| Activity | Time |
|----------|------|
| Reading conceptual sections | 25-30 min |
| Running code examples | 40-45 min |
| Completing exercises | 50-60 min |
| Mini-project | 25-30 min |
| **Total per notebook** | **~2.5 hours** |

### Tips for Success

1. **Have sample images ready** - Keep a folder of test images for experimentation
2. **Monitor GPU memory** - Vision models can OOM; we'll teach you to handle this
3. **Visualize everything** - Always display your model outputs
4. **Compare models** - Try multiple models on the same image
5. **Build incrementally** - The mini-projects are more complex; take breaks
6. **Use Colab for generation** - Image generation benefits most from free GPUs

---

## Course Modules

### Module 1: Image Classification with Vision Transformers

**Time**: ~2.5 hours | **Difficulty**: Beginner | **Prerequisites**: NLP course completed

**Description**: Learn how Vision Transformers (ViT) classify images by treating image patches as tokens. This foundational notebook introduces the vision pipeline and connects to concepts you learned with BERT.

**Key Concepts**:
- Patch embeddings: images as sequences of patches
- Position embeddings for 2D spatial information
- The [CLS] token for classification (same as BERT!)
- ImageNet labels and real-world classification
- Comparing ViT, ConvNeXt, and hybrid models

**Connection to NLP Course**: Just like BERT tokenizes text, ViT "tokenizes" images into patches. The [CLS] token classification approach is identical.

**Mini-Project**: Multi-Label Product Classifier - Build a system that classifies product images into multiple categories (e.g., "clothing", "red", "casual").

---

### Module 2: Object Detection with DETR

**Time**: ~2.5 hours | **Difficulty**: Beginner-Intermediate | **Prerequisites**: Module 1

**Description**: Discover how transformers revolutionized object detection. Learn to locate and classify multiple objects in images using DETR (Detection Transformer).

**Key Concepts**:
- Bounding boxes: (x, y, width, height) coordinates
- Class predictions per detected object
- Confidence thresholds and non-maximum suppression concepts
- Set prediction: predicting all objects at once
- COCO labels and detection benchmarks

**Connection to NLP Course**: Like NER finds entities at specific positions in text, object detection finds objects at specific positions in images. Both produce structured outputs with locations.

**Mini-Project**: Retail Shelf Analyzer - Detect and count products on store shelves, identifying out-of-stock positions.

---

### Module 3: Image Segmentation

**Time**: ~2.5 hours | **Difficulty**: Intermediate | **Prerequisites**: Modules 1-2

**Description**: Go beyond bounding boxes to pixel-perfect understanding. Learn semantic segmentation (what class is each pixel?) and instance segmentation (which object does each pixel belong to?).

**Key Concepts**:
- Semantic vs instance vs panoptic segmentation
- Masks and pixel-level predictions
- SegFormer and Mask2Former architectures
- SAM (Segment Anything Model) for promptable segmentation
- Handling multi-class pixel predictions

**Connection to NLP Course**: Like QA extracts specific spans from text, segmentation extracts specific regions from images. Both require understanding "where" in addition to "what."

**Mini-Project**: Background Remover Tool - Build a tool that segments foreground objects and removes/replaces backgrounds.

---

### Module 4: Image Captioning with BLIP

**Time**: ~2.5 hours | **Difficulty**: Intermediate | **Prerequisites**: Modules 1-3

**Description**: Bridge vision and language by generating textual descriptions of images. Learn how encoder-decoder models process images and produce natural language.

**Key Concepts**:
- Vision encoder + text decoder architecture
- Cross-attention between image and text
- Beam search for caption generation (you know this from NLP!)
- BLIP, GIT, and other captioning models
- Evaluating caption quality (BLEU, CIDEr)

**Connection to NLP Course**: Captioning uses the same encoder-decoder architecture as summarization, but the encoder processes images instead of text. Generation parameters (beam search, temperature) work the same way.

**Mini-Project**: Accessibility Image Describer - Create a tool that generates detailed, accessible descriptions of images for visually impaired users.

---

### Module 5: Image Generation with Stable Diffusion

**Time**: ~2.5 hours | **Difficulty**: Intermediate-Advanced | **Prerequisites**: Modules 1-4

**Description**: Learn how diffusion models generate images from text prompts. Understand the reverse diffusion process and how to control generation.

**Key Concepts**:
- Diffusion process: adding and removing noise
- Text conditioning with CLIP
- Guidance scale and its effect on outputs
- Negative prompts for steering away from concepts
- Image-to-image and inpainting
- LoRA and fine-tuned models

**Connection to NLP Course**: Like text generation predicts tokens step by step, diffusion models "predict" image noise step by step. Both use temperature/guidance to control creativity vs. fidelity.

**Mini-Project**: Concept Art Generator - Build a tool that generates concept art variations with style control and negative prompting.

---

### Module 6: Zero-Shot Image Classification with CLIP

**Time**: ~2.5 hours | **Difficulty**: Intermediate | **Prerequisites**: Modules 1-5

**Description**: Classify images into categories you define at runtime—no training required. Learn how CLIP aligns images and text in a shared embedding space.

**Key Concepts**:
- Contrastive learning: images and text in same space
- Zero-shot transfer to new categories
- Prompt engineering for vision (yes, prompts matter for images!)
- Comparing CLIP variants (ViT-B, ViT-L)
- When zero-shot beats fine-tuning

**Connection to NLP Course**: This directly parallels zero-shot text classification. Instead of NLI-based classification, CLIP uses image-text similarity. Same concept, different mechanism.

**Mini-Project**: Content Moderation System - Build a zero-shot content moderator that flags images based on configurable policy categories.

---

### Module 7: Visual Question Answering

**Time**: ~2.5 hours | **Difficulty**: Intermediate-Advanced | **Prerequisites**: Modules 1-6

**Description**: Answer natural language questions about images. Learn how models combine visual understanding with language reasoning.

**Key Concepts**:
- VQA task formulation
- Vision-language fusion strategies
- BLIP for VQA vs. captioning
- Handling different question types (counting, color, spatial)
- Chain-of-thought for visual reasoning

**Connection to NLP Course**: VQA is question answering applied to images. Instead of extracting answers from text context, models extract answers from visual context. The question understanding is identical.

**Mini-Project**: Interactive Image Explorer - Build a conversational interface that answers follow-up questions about uploaded images.

---

### Module 8: Image Embeddings and Similarity Search

**Time**: ~2.5 hours | **Difficulty**: Intermediate | **Prerequisites**: Modules 1-7

**Description**: Represent images as vectors for similarity search, clustering, and retrieval. Learn to build image search systems using embeddings.

**Key Concepts**:
- Extracting embeddings from vision models
- CLIP vs. ViT embeddings
- Cosine similarity for image matching
- Approximate nearest neighbor search
- Building a reverse image search system
- Cross-modal retrieval (text → image, image → image)

**Connection to NLP Course**: Directly parallels text embeddings. The same principles apply: similar things have similar vectors. We can even mix text and image embeddings with CLIP.

**Mini-Project**: Visual Product Search - Build a "find similar products" feature that retrieves visually similar items from a catalog.

---

### Module 9: Document Understanding with LayoutLM

**Time**: ~2.5 hours | **Difficulty**: Advanced | **Prerequisites**: Modules 1-8

**Description**: Extract information from documents that combine text, layout, and visual elements. Learn how transformers understand forms, receipts, and business documents.

**Key Concepts**:
- Document AI: OCR + layout + semantics
- LayoutLMv3 architecture
- Spatial embeddings for 2D document layout
- Document classification and key-value extraction
- Handling tables and forms
- Donut: OCR-free document understanding

**Connection to NLP Course**: Document understanding is NER + vision. Models must understand both the text content and its spatial arrangement, similar to how NER understands tokens in sequence.

**Mini-Project**: Invoice Parser - Build an automated invoice processor that extracts vendor, amounts, line items, and dates from scanned invoices.

---

### Module 10: Vision Pipeline Internals (Capstone)

**Time**: ~2.5 hours | **Difficulty**: Advanced | **Prerequisites**: Modules 1-9 (all)

**Description**: The capstone that ties everything together. Learn what happens inside a vision pipeline: image preprocessing, feature extraction, and output processing.

**Key Concepts**:
- Three-stage vision pipeline architecture
- Image preprocessing: resize, normalize, tensor conversion
- Feature extractors and image processors
- Working with raw model outputs
- Batch processing for efficiency
- Building custom vision pipelines
- Optimizing for production (quantization, ONNX)

**Connection to NLP Course**: This directly parallels the NLP Pipeline Internals notebook. Same three stages (preprocessing, inference, postprocessing), but with images instead of text.

**Mini-Project**: Custom Vision Pipeline - Build a production-ready classification pipeline with preprocessing, batching, caching, and metrics logging.

---

## Quick Reference (Cheat Sheet)

### 1. Image Classification
```python
from transformers import pipeline
classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
result = classifier("image.jpg")
```

### 2. Object Detection
```python
from transformers import pipeline
detector = pipeline("object-detection", model="facebook/detr-resnet-50")
result = detector("image.jpg")
```

### 3. Image Segmentation
```python
from transformers import pipeline
segmenter = pipeline("image-segmentation", model="facebook/maskformer-swin-base-coco")
result = segmenter("image.jpg")
```

### 4. Image Captioning
```python
from transformers import pipeline
captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
result = captioner("image.jpg")
```

### 5. Image Generation
```python
from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
image = pipe("a photo of an astronaut riding a horse").images[0]
```

### 6. Zero-Shot Image Classification
```python
from transformers import pipeline
classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
result = classifier("image.jpg", candidate_labels=["cat", "dog", "bird"])
```

### 7. Visual Question Answering
```python
from transformers import pipeline
vqa = pipeline("visual-question-answering", model="Salesforce/blip-vqa-base")
result = vqa(image="image.jpg", question="What color is the car?")
```

### 8. Image Feature Extraction
```python
from transformers import pipeline
extractor = pipeline("image-feature-extraction", model="google/vit-base-patch16-224")
features = extractor("image.jpg")
```

### 9. Document Question Answering
```python
from transformers import pipeline
doc_qa = pipeline("document-question-answering", model="impira/layoutlm-document-qa")
result = doc_qa(image="document.png", question="What is the total?")
```

### 10. Manual Vision Pipeline
```python
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch

processor = AutoImageProcessor.from_pretrained("model-name")
model = AutoModelForImageClassification.from_pretrained("model-name")

image = Image.open("image.jpg")
inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
probs = torch.softmax(outputs.logits, dim=-1)
```

---

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `CUDA out of memory` | Use smaller model, reduce image size, or use `model.to("cpu")` |
| Image loading errors | Ensure PIL is installed, check file path and format |
| Slow inference | Use GPU, enable half precision (`torch.float16`), batch images |
| Poor detection results | Lower confidence threshold, try different model |
| Diffusion OOM | Use `enable_attention_slicing()`, reduce image size |
| Color channel errors | Ensure RGB format: `image.convert("RGB")` |

### Model Download Locations

Models are cached at: `~/.cache/huggingface/hub/`

To clear cache: `rm -rf ~/.cache/huggingface/hub/`

### GPU Memory Management

```python
# Check GPU memory
torch.cuda.memory_allocated() / 1e9  # GB used

# Clear cache
torch.cuda.empty_cache()

# Use half precision
model = model.half()  # or model.to(torch.float16)
```

---

## What's Next?

After completing this course, you're ready to explore:

### Immediate Next Steps

1. **Fine-tuning Vision Models**: Train on your own image datasets
   - Use `Trainer` API with image datasets
   - Try LoRA for efficient fine-tuning

2. **Video Understanding**: Extend to temporal data
   - VideoMAE for video classification
   - Video captioning and QA

3. **3D Vision**: Depth estimation, 3D reconstruction
   - Depth Anything, MiDaS
   - Point cloud processing

### Advanced Topics

- **Model Optimization**: Quantization, pruning, ONNX export
- **Multimodal Agents**: Combining vision with LLM reasoning
- **Real-time Inference**: Optimizing for edge devices
- **Synthetic Data**: Using generation for training data augmentation

---

## Course Completion Checklist

- [ ] Module 1: Image Classification completed
- [ ] Module 2: Object Detection completed
- [ ] Module 3: Image Segmentation completed
- [ ] Module 4: Image Captioning completed
- [ ] Module 5: Image Generation completed
- [ ] Module 6: Zero-Shot Image Classification completed
- [ ] Module 7: Visual Question Answering completed
- [ ] Module 8: Image Embeddings completed
- [ ] Module 9: Document Understanding completed
- [ ] Module 10: Vision Pipeline Internals completed
- [ ] All mini-projects built
- [ ] Experimented with own images

**Congratulations on completing the Vision Transformers course!**
