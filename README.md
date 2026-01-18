# 10 Things to Try with Vision Transformers

A comprehensive course for learning Hugging Face Vision Transformers through 10 hands-on notebooks.

**Total Course Time**: ~25 hours (10 notebooks × ~2.5 hours each)

**Target Audience**: ML practitioners who have completed the [NLP Transformers course](https://github.com/buildLittleWorlds/10-things-to-try-with-hugging-face) (or equivalent)

**What You'll Build**: By the end of this course, you'll understand how vision transformers work, be able to use Hugging Face pipelines for common computer vision tasks, and have the skills to build multimodal applications that combine vision and language.

---

## Quick Start

Click any badge below to open a notebook directly in Google Colab—no setup required:

| # | Module | Open in Colab |
|---|--------|---------------|
| 1 | **Image Classification** - Learn ViT architecture and patch embeddings | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/01-image-classification.ipynb) |
| 2 | **Object Detection** - Locate objects with DETR and bounding boxes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/02-object-detection.ipynb) |
| 3 | **Image Segmentation** - Pixel-perfect understanding with masks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/03-image-segmentation.ipynb) |
| 4 | **Image Captioning** - Generate text descriptions with BLIP | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/04-image-captioning.ipynb) |
| 5 | **Image Generation** - Create images with Stable Diffusion | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/05-image-generation.ipynb) |
| 6 | **Zero-Shot Image Classification** - Classify without training using CLIP | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/06-zero-shot-image-classification.ipynb) |
| 7 | **Visual Question Answering** - Answer questions about images | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/07-visual-question-answering.ipynb) |
| 8 | **Image Embeddings** - Similarity search and retrieval | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/08-image-embeddings.ipynb) |
| 9 | **Document Understanding** - Extract data from documents with LayoutLM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/09-document-understanding.ipynb) |
| 10 | **Vision Pipeline Internals** (Capstone) - Understand what happens under the hood | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/buildLittleWorlds/10-things-to-try-vision-transformers/blob/main/10-vision-pipeline-internals.ipynb) |

---

## Course Structure

The notebooks are designed to be completed **in order**. Each builds on concepts from previous ones:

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
├── 8. Image Embeddings → Vector search, retrieval
└── 9. Document Understanding → OCR + layout, LayoutLM

Notebook 10: Capstone
└── 10. Vision Pipeline Internals → Preprocessing to postprocessing
```

---

## Connection to NLP Course

This course parallels the [NLP Transformers course](https://github.com/buildLittleWorlds/10-things-to-try-with-hugging-face):

| NLP Course | Vision Course | Connection |
|------------|---------------|------------|
| Fill-Mask | Image Classification | Foundational pipeline concept |
| NER | Object Detection | Localization tasks |
| Question Answering | Image Segmentation | Position-based extraction |
| Summarization | Image Captioning | Encoder-decoder generation |
| Text Generation | Image Generation | Creative generation |
| Zero-Shot Classification | Zero-Shot Image Classification | Same concept, different modality |
| Translation | Visual QA | Cross-domain transformation |
| Embeddings | Image Embeddings | Vector representations |
| Sentiment Models | Document Understanding | Comparing model approaches |
| Pipeline Internals | Vision Pipeline Internals | Under the hood |

---

## What You'll Learn

| Module | Key Concepts | Mini-Project |
|--------|--------------|--------------|
| **1. Image Classification** | Patch embeddings, ViT, [CLS] token, ImageNet | Multi-Label Product Classifier |
| **2. Object Detection** | Bounding boxes, DETR, COCO labels, confidence thresholds | Retail Shelf Analyzer |
| **3. Image Segmentation** | Semantic/instance/panoptic, masks, Mask2Former | Background Remover Tool |
| **4. Image Captioning** | BLIP, cross-attention, beam search, BLEU scores | Accessibility Image Describer |
| **5. Image Generation** | Stable Diffusion, guidance scale, negative prompts, schedulers | Concept Art Generator |
| **6. Zero-Shot Classification** | CLIP, contrastive learning, prompt engineering | Content Moderation System |
| **7. Visual QA** | BLIP-VQA, question types, confidence interpretation | Interactive Image Explorer |
| **8. Image Embeddings** | ViT vs CLIP embeddings, cosine similarity, cross-modal search | Visual Product Search |
| **9. Document Understanding** | LayoutLM, Donut, 2D position embeddings, document QA | Invoice Parser |
| **10. Pipeline Internals** | ImageProcessor, preprocessing, attention maps, batch processing | Custom Vision Pipeline |

---

## Time Estimates

| Activity | Time |
|----------|------|
| Reading conceptual sections | 25-30 min |
| Running code examples | 40-45 min |
| Completing exercises | 50-60 min |
| Mini-project | 25-30 min |
| **Total per notebook** | **~2.5 hours** |

---

## Prerequisites

- Completed [NLP Transformers course](https://github.com/buildLittleWorlds/10-things-to-try-with-hugging-face) (or equivalent)
- Python 3.9+
- (Recommended) GPU with 8GB+ VRAM, or use Google Colab

If running locally:
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install transformers torch torchvision pillow accelerate diffusers matplotlib numpy
```

### Hardware Requirements

| Task | GPU Memory Needed |
|------|-------------------|
| Classification, Detection, Segmentation | 4-8GB |
| Captioning, VQA, Embeddings | 4-8GB |
| Image Generation | 8-16GB |
| Document Understanding | 4-8GB |

**No GPU?** All notebooks include CPU-compatible options.

---

## Tips for Success

1. **Run every code cell** - Don't just read; execute and observe
2. **Visualize everything** - Vision models need visual output inspection
3. **Monitor GPU memory** - Use `torch.cuda.empty_cache()` when needed
4. **Compare models** - Try multiple models on the same image
5. **Build the mini-projects** - Real understanding comes from building
6. **Use Colab for generation** - Image generation benefits most from free GPUs
7. **Check solutions only after trying** - Struggle builds understanding

---

## What's Next?

After completing this course:

- **Fine-tuning**: Train vision models on your own datasets
- **Video Understanding**: VideoMAE, video captioning and QA
- **3D Vision**: Depth estimation with Depth Anything, MiDaS
- **Multimodal Agents**: Combine vision with LLM reasoning
- **Deployment**: ONNX export, quantization, edge devices

---

## Resources

- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers)
- [Hugging Face Diffusers Docs](https://huggingface.co/docs/diffusers)
- [NLP Transformers Course (prerequisite)](https://github.com/buildLittleWorlds/10-things-to-try-with-hugging-face)
- [Full Course Details](10_things_to_try_vision.md)

---

## License

This course material is provided for educational purposes.
