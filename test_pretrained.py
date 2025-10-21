"""
Test YOLOv8 Pretrained Model
Run this to see object detection in action BEFORE you have your own training data!

The pretrained model can detect 80 common objects from the COCO dataset.
It won't specifically detect "warehouse boxes" yet, but it's great for testing!
"""

from ultralytics import YOLO
import sys
import os

def test_pretrained(image_path=None):
    """
    Test YOLOv8 pretrained model on an image.

    Args:
        image_path: Path to image file. If None, downloads a test image.
    """

    print("=" * 80)
    print("TESTING YOLOV8 PRETRAINED MODEL")
    print("=" * 80)

    print("\nThis pretrained model can detect 80 different objects including:")
    print("  - People, vehicles, animals")
    print("  - Furniture, electronics")
    print("  - Common household items")
    print("  - And more!")
    print("\nNote: It won't specifically detect 'warehouse boxes' until you train")
    print("      on your own data, but you can see how object detection works!")
    print("-" * 80)

    # Load pretrained model (downloads automatically first time ~6MB)
    print("\nLoading pretrained YOLOv8 nano model...")
    print("(First time: this will download ~6MB)")
    model = YOLO('yolov8n.pt')
    print("✓ Model loaded!\n")

    # If no image provided, use a test image
    if image_path is None:
        print("No image provided. Testing on online sample image...")
        # YOLO can accept URLs
        image_path = 'https://ultralytics.com/images/bus.jpg'
        print(f"Using: {image_path}")
    else:
        # Check if file exists
        if not os.path.exists(image_path):
            print(f"ERROR: Image not found: {image_path}")
            print("\nUsage:")
            print("  python test_pretrained.py                    # Use sample image")
            print("  python test_pretrained.py path/to/image.jpg  # Use your image")
            return
        print(f"Testing on: {image_path}")

    print("\nRunning detection...\n")
    print("-" * 80)

    # Run detection with verbose output
    results = model.predict(
        source=image_path,
        conf=0.25,              # Show detections with 25%+ confidence
        save=True,              # Save annotated image
        project='results',      # Save directory
        name='pretrained_test', # Subfolder name
        exist_ok=True,         # Overwrite if exists
        verbose=True           # Show detailed processing logs
    )

    print("DETECTION RESULTS")
    print("-" * 80)

    # Analyze results
    for result in results:
        boxes = result.boxes

        # Show what classes the model can detect
        print(f"\nModel can detect these {len(result.names)} classes:")
        print("-" * 80)
        classes_list = list(result.names.values())
        # Print in columns
        for i in range(0, len(classes_list), 4):
            row = classes_list[i:i+4]
            print("  " + " | ".join(f"{cls:<18}" for cls in row))
        print("-" * 80)

        if len(boxes) == 0:
            print("\n❌ No objects detected in this image")
            print("   Try a different image or lower confidence (--conf 0.1)")
        else:
            print(f"\n✓ Detected {len(boxes)} object(s) in this image:\n")

            # Show each detection
            for i, box in enumerate(boxes, 1):
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = result.names[class_id]

                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                width = int(x2 - x1)
                height = int(y2 - y1)

                print(f"  {i}. {class_name.upper()}")
                print(f"     Confidence: {confidence:.2%}")
                print(f"     Position: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
                print(f"     Size: {width}x{height} pixels")
                print()

    print("=" * 80)
    print("RESULTS SAVED")
    print("=" * 80)

    results_path = os.path.join('results', 'pretrained_test')
    print(f"\n📁 Check: {results_path}/")
    print("   - Annotated image with bounding boxes drawn")
    print("   - Labels show detected objects and confidence scores")

    print("\n" + "=" * 80)
    print("WHAT'S NEXT?")
    print("=" * 80)
    print("\nThis pretrained model is great for testing, but to detect YOUR")
    print("specific warehouse boxes, you need to:")
    print("\n1. Collect 100-200+ images of your warehouse boxes")
    print("2. Label them (draw boxes around each box)")
    print("3. Train the model on your data")
    print("4. Then it will specifically detect warehouse boxes!")
    print("\nSee GETTING_STARTED.md for full instructions.")
    print("=" * 80)


if __name__ == "__main__":
    # Get image path from command line if provided
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    test_pretrained(image_path)
