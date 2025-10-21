# Roboflow Pretrained Box Detector - Quick Start

## What This Is

Use a pretrained model from Roboflow that's **already trained on 1,463 cardboard box images**. No training needed - works immediately!

## Setup (One Time)

### 1. Get Free Roboflow API Key

1. Go to: https://roboflow.com
2. Sign up (free account)
3. Click your profile → **Roboflow API**
4. Copy your API key (looks like: `abc123xyz...`)

### 2. Install Dependencies

```bash
cd warehouse_box_detection

# If not using venv yet:
pip install roboflow

# OR if using venv (recommended):
source venv/bin/activate
pip install roboflow
```

### 3. Set API Key (Choose One Method)

**Method A: Environment Variable (Recommended)**
```bash
# Add to your ~/.bashrc or ~/.zshrc
export ROBOFLOW_API_KEY="your_api_key_here"

# Or just for this session:
export ROBOFLOW_API_KEY="your_api_key_here"
```

**Method B: Pass as Argument**
```bash
python test_roboflow.py image.jpg YOUR_API_KEY
```

## Usage

### Basic Detection

```bash
# With environment variable set:
python test_roboflow.py path/to/warehouse/image.jpg

# OR with API key as argument:
python test_roboflow.py path/to/warehouse/image.jpg YOUR_API_KEY
```

### Adjust Confidence Threshold

```bash
# Higher confidence (fewer detections, more accurate)
python test_roboflow.py image.jpg YOUR_API_KEY 60

# Lower confidence (more detections, might include false positives)
python test_roboflow.py image.jpg YOUR_API_KEY 20

# Default is 40%
```

## What You'll See

```
================================================================================
ROBOFLOW PRETRAINED CARDBOARD BOX DETECTOR
================================================================================

This model is specifically trained to detect CARDBOARD BOXES!
Model: 'Cardboard box detection by AI'
Training: 1,463 cardboard box images
--------------------------------------------------------------------------------

Image: warehouse.jpg
Confidence Threshold: 40%

Connecting to Roboflow...
✓ Connected to Roboflow

Loading pretrained cardboard box detection model...
✓ Model loaded!

Running detection...

DETECTION RESULTS
--------------------------------------------------------------------------------

✓ Detected 5 cardboard box(es):

  1. CARDBOARD-BOX
     Confidence: 87.34%
     Center: (320, 240)
     Size: 150x200 pixels
     Box: (245, 140) to (395, 340)

  2. CARDBOARD-BOX
     Confidence: 92.15%
     Center: (580, 380)
     Size: 180x220 pixels
     Box: (490, 270) to (670, 490)

  [...]

📁 Annotated image saved to: results/roboflow_detection.jpg
```

## Output

- **Terminal**: Detailed detection info for each box
- **Saved Image**: `results/roboflow_detection.jpg` with bounding boxes drawn

## Roboflow API Limits

### Free Tier
- Limited API calls per month
- Great for testing and small projects

### Unlimited Usage
You can **download the model** for offline use:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("ai-umx24").project("cardboard-box-detection-ru19a")
dataset = project.version(2).download("yolov8")

# Then train/use with local YOLOv8
from ultralytics import YOLO
model = YOLO('path/to/downloaded/weights.pt')
results = model.predict('image.jpg')
```

## When to Use Roboflow vs Custom Training

### Use Roboflow Pretrained (Easy & Fast) ✓
- Standard cardboard boxes
- Similar to training images
- Quick prototyping
- Don't have 100+ labeled images yet

### Train Custom Model (Better Accuracy)
- Specific box types/brands
- Unique warehouse environment
- Need higher accuracy
- Have time to collect/label data

### Hybrid Approach (Best) ⭐
1. Start with Roboflow pretrained (test immediately)
2. Collect your own images while testing
3. Fine-tune Roboflow model OR train YOLOv8 on your data
4. Deploy custom model

## Alternative Roboflow Models

If the default model doesn't work well, try these:

### 1. "Cardboardbox detection by Directed Technologies"
```python
project = rf.workspace("directed-technologies").project("cardboardbox-detection")
model = project.version(1).model
```

### 2. "Cardboard Box Detection by Cardbox Damage Detection"
```python
project = rf.workspace("cardbox-damage-detection").project("cardboard-box-detection")
model = project.version(1).model
```

### 3. Search Roboflow Universe
- Go to: https://universe.roboflow.com
- Search: "cardboard box" or "shipping box"
- Browse available pretrained models
- Get API code from model page

## Troubleshooting

### "Invalid API Key"
- Check you copied the full key
- Try regenerating key on Roboflow website
- Make sure no extra spaces in key

### "No boxes detected"
- Lower confidence threshold: `python test_roboflow.py image.jpg KEY 20`
- Try different image
- Check if boxes are clearly visible
- Model might not work for your specific box types

### "Connection Error"
- Check internet connection
- Roboflow might be down (rare)
- Try again in a few minutes

### "Rate Limit Exceeded"
- Free tier has monthly limits
- Download model for offline use
- Or upgrade Roboflow plan

## Next Steps

1. **Test on your warehouse images** - See if it works out of the box
2. **If good enough** - Use via Roboflow API or download for offline
3. **If needs improvement** - Collect your images and train custom model

## Comparison: Roboflow vs YOLOv8 Training

| Feature | Roboflow Pretrained | Custom YOLOv8 Training |
|---------|-------------------|----------------------|
| **Setup Time** | 5 minutes | 2-3 hours |
| **Your Images Needed** | 0 | 100-200+ |
| **Labeling Required** | No | Yes (1-3 hours) |
| **Training Time** | None | 30min - few hours |
| **Accuracy** | Good for general boxes | Excellent for YOUR boxes |
| **Cost** | Free tier limited | Free, unlimited |
| **Internet Required** | Yes (unless downloaded) | No |

Both approaches are in this project - you can try both and see what works best!
