# Getting Started - Warehouse Box Detection

## What We Built

A complete YOLOv8-based system for detecting boxes in warehouse environments. The system uses deep learning to identify and draw bounding boxes around boxes in images or video.

## Complete Workflow

### Phase 1: Setup (Do This Now)

```bash
# Navigate to project
cd warehouse_box_detection

# Install dependencies
pip install -r requirements.txt
```

This installs:
- **ultralytics** - YOLOv8 framework
- **opencv-python** - Image/video processing
- **torch** - Deep learning engine
- **numpy, pillow, matplotlib** - Data handling and visualization

### Phase 2: Using Pretrained Model (Before You Have Custom Data)

YOLOv8 comes with pretrained models that can already detect common objects including boxes! You can test it right now.

#### Test with Pretrained Model

```bash
# Download and test with a pretrained model on any image
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt'); results = model.predict('your_image.jpg', save=True)"
```

Or create a simple test script:

```python
from ultralytics import YOLO

# Load pretrained model (downloads automatically first time)
model = YOLO('yolov8n.pt')

# Run detection on an image
results = model.predict(
    source='path/to/your/image.jpg',  # Your image path
    conf=0.25,                         # Confidence threshold
    save=True,                         # Save results
    project='results',                 # Save to results folder
    name='pretrained_test'            # Subfolder name
)

# Print what was detected
for result in results:
    boxes = result.boxes
    print(f"Detected {len(boxes)} objects")
    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names[class_id]
        print(f"  - {class_name}: {confidence:.2%}")
```

**What it detects:** The pretrained COCO model knows 80 classes including:
- person, bicycle, car, motorbike, aeroplane, bus, train, truck, boat
- bottle, wine glass, cup, fork, knife, spoon, bowl
- chair, sofa, bed, dining table, toilet
- tv, laptop, mouse, keyboard, cell phone
- book, clock, vase, scissors, teddy bear, hair drier, toothbrush
- **And more...** but NOT specific "box" or "cardboard box" (it might detect them as other objects)

### Phase 3: Collect Your Data

When you're ready to detect YOUR specific warehouse boxes:

#### Step 1: Take Photos
- **How many?** 100-200 minimum (more is better)
- **Variety is key:**
  - Different box sizes and types
  - Various lighting (bright, dim, shadows)
  - Different angles (front, side, top, far, close)
  - Boxes stacked, single, on pallets, on shelves
  - Empty areas too (so model learns what's NOT a box)
  - Challenging cases (damaged, partially visible, obscured)

#### Step 2: Label Your Images

**Option A: Roboflow (Easiest - Recommended)**
1. Go to https://roboflow.com (free account)
2. Create new project "Warehouse Boxes"
3. Upload your images
4. Click and drag to draw boxes around each box
5. Label as "box"
6. Export as "YOLOv8" format
7. Download and extract to `raw_data/` folder

**Option B: LabelImg (Desktop Tool)**
```bash
pip install labelImg
labelImg
```
- Open image directory
- Press 'W' to draw rectangle
- Label as "box"
- Press 'D' for next image
- Files auto-save as .txt

**Option C: Makesense.ai (Web-based, Free)**
1. Go to https://www.makesense.ai
2. Drop images
3. Select "Object Detection"
4. Add label "box"
5. Draw rectangles
6. Export as "YOLO" format

#### Label File Format
Each image needs a .txt file with same name:
- `warehouse1.jpg` → `warehouse1.txt`

Format: `class_id x_center y_center width height`
- All values normalized 0.0 to 1.0
- Example: `0 0.5 0.5 0.3 0.4` (box at center, 30% wide, 40% tall)

### Phase 4: Organize Dataset

Put your raw images and labels in:
```
warehouse_box_detection/
  raw_data/
    images/     # All your .jpg/.png files
    labels/     # All your .txt files
```

Then run:
```bash
python scripts/prepare_dataset.py
```

This automatically splits into train/val/test sets (70%/20%/10%).

### Phase 5: Train Your Model

```bash
# Basic training (uses nano model, fastest)
python scripts/train.py

# Use larger model for better accuracy (slower)
python scripts/train.py --model s

# More epochs for better training
python scripts/train.py --epochs 100

# All options
python scripts/train.py --model m --epochs 100 --batch 8
```

**Model sizes:**
- `n` (nano) - Fastest, smallest, good for real-time
- `s` (small) - Fast, balanced
- `m` (medium) - Good accuracy/speed tradeoff ⭐ Recommended
- `l` (large) - High accuracy, slower
- `x` (xlarge) - Highest accuracy, slowest

**Training takes:** 30 minutes to several hours depending on:
- Number of images
- Model size
- Your computer's GPU (faster) or CPU (slower)

**What you'll see:**
```
Epoch  Loss   mAP50  mAP50-95  Precision  Recall
  1    0.8    0.45   0.25      0.60       0.55
  2    0.6    0.65   0.40      0.70       0.68
  ...
 50    0.2    0.92   0.78      0.95       0.93
```

- **Loss** - Lower is better (how wrong the model is)
- **mAP** - Higher is better (detection accuracy, 0 to 1)
- **Precision** - When it says "box", how often correct?
- **Recall** - Of all real boxes, how many did it find?

**Results saved to:**
- `runs/detect/warehouse_boxes/weights/best.pt` - Best model
- `runs/detect/warehouse_boxes/results.png` - Training graphs
- `models/warehouse_box_detector.pt` - Copy for easy access

### Phase 6: Use Your Trained Model

#### Detect in Single Image
```bash
python scripts/detect.py --source test_image.jpg
```

#### Detect in Video
```bash
python scripts/detect.py --source warehouse_video.mp4
```

#### Detect in Directory (Batch)
```bash
python scripts/detect.py --source test_images/
```

#### Real-time Webcam
```bash
python scripts/detect.py --source 0 --realtime
```

#### Adjust Confidence Threshold
```bash
# Show only high-confidence detections
python scripts/detect.py --source image.jpg --conf 0.7

# Show all possible detections (more false positives)
python scripts/detect.py --source image.jpg --conf 0.1
```

**Output:**
- Annotated images/video with bounding boxes
- Saved to `results/detections/`
- Coordinates saved to `.txt` files
- Console shows: number of boxes, positions, confidence scores

## Understanding Results

### Good Training Results
- Loss decreases steadily
- mAP increases to 0.85+
- Precision and Recall both above 0.8

### Poor Training Results
If accuracy is low:
1. **Not enough data** - Collect 200+ images
2. **Not enough variety** - More angles, lighting, box types
3. **Poor labels** - Check bounding boxes are accurate
4. **Not enough training** - Increase epochs to 100-200
5. **Wrong model size** - Try larger model (m or l)

### Detection Issues

**No boxes detected:**
- Lower confidence: `--conf 0.1`
- Check if model trained properly
- Verify test image is similar to training images

**Too many false detections:**
- Raise confidence: `--conf 0.5`
- Add more training images with empty spaces
- Add more negative examples during training

**Boxes in wrong places:**
- Check label accuracy
- Add more training images from similar angles
- Train longer

## File Structure Explained

```
warehouse_box_detection/
├── requirements.txt              # Python dependencies
├── data.yaml                     # Dataset configuration (paths, classes)
├── README.md                     # Full documentation
├── GETTING_STARTED.md           # This file - step-by-step guide
│
├── dataset/                      # Organized training data
│   ├── images/
│   │   ├── train/               # 70% - Model learns from these
│   │   ├── val/                 # 20% - Checks progress during training
│   │   └── test/                # 10% - Final testing
│   └── labels/                   # Bounding box coordinates
│       ├── train/
│       ├── val/
│       └── test/
│
├── raw_data/                     # Your original data (before organizing)
│   ├── images/                  # Put all images here
│   └── labels/                  # Put all label files here
│
├── scripts/
│   ├── prepare_dataset.py       # Splits data into train/val/test
│   ├── train.py                 # Trains the model
│   └── detect.py                # Runs detection
│
├── models/                       # Trained models saved here
│   └── warehouse_box_detector.pt  # Your trained model
│
├── runs/                         # Training results
│   └── detect/
│       └── warehouse_boxes/
│           ├── weights/
│           │   ├── best.pt      # Best model during training
│           │   └── last.pt      # Most recent checkpoint
│           ├── results.png      # Training graphs
│           └── confusion_matrix.png
│
└── results/                      # Detection outputs
    └── detections/              # Processed images with boxes drawn
```

## Quick Start Commands

```bash
# 1. Install
cd warehouse_box_detection
pip install -r requirements.txt

# 2. Test pretrained model (works now!)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').predict('image.jpg', save=True)"

# 3. Later: Prepare your dataset
python scripts/prepare_dataset.py

# 4. Later: Train on your data
python scripts/train.py

# 5. Later: Detect with your model
python scripts/detect.py --source new_image.jpg
```

## Common Issues

### "ModuleNotFoundError: No module named 'ultralytics'"
```bash
pip install -r requirements.txt
```

### "CUDA out of memory"
Reduce batch size:
```bash
python scripts/train.py --batch 8  # or 4
```

### "No such file or directory: data.yaml"
Make sure you're running commands from `warehouse_box_detection/` directory.

### Pretrained model detects wrong things
That's expected! The pretrained model knows general objects, not YOUR specific boxes. You need to train on your custom dataset to detect warehouse boxes accurately.

## Next Steps

1. **Right now:** Test the pretrained model on any image you have
2. **This week:** Collect 100-200 warehouse box images
3. **Label them:** Use Roboflow (easiest)
4. **Train:** Run the training script
5. **Deploy:** Use your trained model in production

## Resources

- YOLOv8 Documentation: https://docs.ultralytics.com
- Roboflow (labeling): https://roboflow.com
- LabelImg: https://github.com/heartexlabs/labelImg
- YOLO Format Guide: https://docs.ultralytics.com/datasets/detect/

## Support

Check the individual script files - they have extensive comments explaining each step. All scripts include detailed error messages to guide you if something goes wrong.
