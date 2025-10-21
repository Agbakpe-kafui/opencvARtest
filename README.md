# Warehouse Box Detection with YOLOv8

This project uses YOLOv8 (You Only Look Once version 8) to detect boxes in warehouse environments.

## What is YOLO?
YOLO is a real-time object detection system that:
- Looks at an image once and identifies all objects
- Draws bounding boxes around detected objects
- Runs fast enough for real-time video (30+ frames per second)

## Project Structure
```
warehouse_box_detection/
├── dataset/              # Your training data goes here
│   ├── images/          # Image files
│   │   ├── train/       # Training images (70-80% of data)
│   │   ├── val/         # Validation images (10-20% of data)
│   │   └── test/        # Test images (10% of data)
│   └── labels/          # Label files (coordinates of boxes)
│       ├── train/       # Training labels
│       ├── val/         # Validation labels
│       └── test/        # Test labels
├── models/              # Saved model weights go here
├── scripts/             # Python scripts
├── results/             # Detection results saved here
└── data.yaml            # Dataset configuration
```

## Step-by-Step Guide

### 1. Install Dependencies
```bash
cd warehouse_box_detection
pip install -r requirements.txt
```

### 2. Collect Images
You need to collect images of boxes in your warehouse:
- **How many?** Start with 100-200 images minimum (more is better)
- **What kind?**
  - Different box sizes and types
  - Various lighting conditions (bright, dim, shadows)
  - Different angles and distances
  - Boxes stacked, single, on pallets, on shelves
  - Include empty spaces too (so model learns what's NOT a box)

**Tips:**
- Use your phone camera or warehouse security cameras
- Mix of close-up and far-away shots
- Include challenging cases (damaged boxes, partially visible boxes)

### 3. Label Your Images
You need to draw bounding boxes around each box in your images.

**Easy Option - Use Roboflow (Recommended for beginners):**
1. Go to https://roboflow.com (free account)
2. Create a new project "Warehouse Boxes"
3. Upload your images
4. Click each box and draw a rectangle around it
5. Label it as "box"
6. Export in "YOLOv8" format
7. Download and extract to the `dataset/` folder

**Alternative - Use LabelImg:**
```bash
pip install labelImg
labelImg
```
- Open directory with your images
- Press 'W' to draw a box
- Label it as "box"
- Press 'D' to go to next image
- Save (creates .txt files automatically)

### 4. Organize Your Dataset
After labeling, organize files:
- Put 70-80% of images in `dataset/images/train/` and corresponding labels in `dataset/labels/train/`
- Put 10-20% in `val/` folders (validation - tests during training)
- Put 10% in `test/` folders (final testing)

Or use the provided script:
```bash
python scripts/prepare_dataset.py
```

### 5. Train the Model
```bash
python scripts/train.py
```

This will:
- Download a pretrained YOLOv8 model (trained on common objects)
- Fine-tune it on YOUR warehouse box images
- Take 30 minutes to several hours depending on your dataset size
- Save the best model to `models/best.pt`

### 6. Test Detection
```bash
python scripts/detect.py --image path/to/warehouse/image.jpg
```

This will:
- Load your trained model
- Detect boxes in the image
- Draw bounding boxes
- Save result to `results/` folder

## What Happens During Training?

1. **Epochs**: The model looks at your entire training dataset multiple times (default: 50 epochs)
2. **Batches**: Processes multiple images at once (default: 16 images per batch)
3. **Learning**: Adjusts internal parameters to better recognize YOUR specific boxes
4. **Validation**: After each epoch, tests on validation images to check if it's improving
5. **Best Model**: Automatically saves the best performing version

## Understanding the Output

When you run detection, you'll see:
- **Bounding boxes**: Rectangles around detected boxes
- **Confidence score**: How sure the model is (0.0 to 1.0)
  - 0.95 = 95% confident it's a box
  - 0.45 = 45% confident (might be a false detection)

## Next Steps After Training

1. Test on new warehouse images
2. If accuracy is low:
   - Collect more images
   - Add more variety (different lighting, angles)
   - Label more carefully
   - Train for more epochs
3. Deploy to warehouse cameras for real-time detection

## Need Help?
- Check the scripts - they have detailed comments
- YOLOv8 docs: https://docs.ultralytics.com
- Common issue: "No boxes detected" → Lower confidence threshold in detect.py
