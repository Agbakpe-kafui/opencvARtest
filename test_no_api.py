"""
Test Box Detection WITHOUT API Key

This script uses YOLOv8's pretrained COCO model to detect box-like objects.
No API key needed, works completely offline after first download.

While COCO doesn't have "cardboard box" class, it can detect:
- suitcase (often detects boxes)
- backpack (sometimes detects boxes)
- handbag (might detect small boxes)
- book (might detect flat boxes)

This is just for testing - for real warehouse box detection, you'll need
either Roboflow API or custom training.
"""

from ultralytics import YOLO
import sys
import os

def test_box_detection_no_api(image_path, confidence=0.25):
    """
    Test box detection using COCO pretrained model (no API needed).

    Args:
        image_path: Path to image file
        confidence: Confidence threshold (0.0 to 1.0)
    """

    print("=" * 80)
    print("BOX DETECTION TEST (NO API KEY NEEDED)")
    print("=" * 80)

    print("\nUsing YOLOv8 pretrained on COCO dataset")
    print("Looking for box-like objects: suitcase, backpack, handbag, book")
    print("\nNote: This won't specifically detect 'cardboard box', but let's see")
    print("      what it finds! For accurate box detection, use Roboflow or")
    print("      train a custom model.")
    print("-" * 80)

    # Check if image exists
    if not os.path.exists(image_path):
        print(f"\nERROR: Image not found: {image_path}")
        print("\nUsage:")
        print("  python test_no_api.py path/to/image.jpg")
        print("  python test_no_api.py path/to/image.jpg 0.3  # custom confidence")
        return

    print(f"\nImage: {image_path}")
    print(f"Confidence Threshold: {confidence}")

    # Load pretrained YOLOv8 model
    print("\nLoading YOLOv8 pretrained model...")
    print("(First time: downloads ~6MB)")
    model = YOLO('yolov8n.pt')
    print("✓ Model loaded!")

    # Classes that might be boxes
    box_like_classes = ['suitcase', 'backpack', 'handbag', 'book', 'bowl',
                        'vase', 'bottle', 'cup', 'laptop', 'keyboard']

    print("\nRunning detection...")
    print("-" * 80)

    # Run detection with verbose output
    results = model.predict(
        source=image_path,
        conf=confidence,
        save=True,
        project='results',
        name='no_api_test',
        exist_ok=True,
        verbose=True
    )

    print("\nDETECTION RESULTS")
    print("-" * 80)

    # Analyze results
    for result in results:
        boxes = result.boxes

        # First show ALL detections
        if len(boxes) == 0:
            print("\n❌ No objects detected at all")
            print(f"   Try lowering confidence: python test_no_api.py {image_path} 0.1")
        else:
            print(f"\n✓ Detected {len(boxes)} object(s) total:\n")

            box_like_found = []
            other_objects = []

            # Categorize detections
            for i, box in enumerate(boxes, 1):
                class_id = int(box.cls[0])
                confidence_score = float(box.conf[0])
                class_name = result.names[class_id]

                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                width = int(x2 - x1)
                height = int(y2 - y1)

                detection_info = {
                    'num': i,
                    'class': class_name,
                    'confidence': confidence_score,
                    'position': (int(x1), int(y1), int(x2), int(y2)),
                    'size': (width, height)
                }

                if class_name in box_like_classes:
                    box_like_found.append(detection_info)
                else:
                    other_objects.append(detection_info)

            # Show box-like objects first
            if box_like_found:
                print("📦 BOX-LIKE OBJECTS DETECTED:")
                print("-" * 80)
                for det in box_like_found:
                    print(f"  {det['num']}. {det['class'].upper()} ⭐")
                    print(f"     Confidence: {det['confidence']:.2%}")
                    print(f"     Position: ({det['position'][0]}, {det['position'][1]}) "
                          f"to ({det['position'][2]}, {det['position'][3]})")
                    print(f"     Size: {det['size'][0]}x{det['size'][1]} pixels")
                    print()

            # Show other objects
            if other_objects:
                print("🔍 OTHER OBJECTS DETECTED:")
                print("-" * 80)
                for det in other_objects:
                    print(f"  {det['num']}. {det['class'].upper()}")
                    print(f"     Confidence: {det['confidence']:.2%}")
                    print(f"     Position: ({det['position'][0]}, {det['position'][1]}) "
                          f"to ({det['position'][2]}, {det['position'][3]})")
                    print(f"     Size: {det['size'][0]}x{det['size'][1]} pixels")
                    print()

            if not box_like_found:
                print("\n⚠️  No box-like objects found (suitcase, backpack, handbag, book)")
                print("    The model detected other objects, but nothing resembling boxes")

    print("=" * 80)
    print("RESULTS SAVED")
    print("=" * 80)

    results_path = os.path.join('results', 'no_api_test')
    print(f"\n📁 Check: {results_path}/")
    print("   - Annotated image with all detections")

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)

    print("\n⚠️  Important Notes:")
    print("  1. COCO model doesn't have 'cardboard box' class")
    print("  2. It might detect boxes as 'suitcase', 'backpack', etc.")
    print("  3. It will likely MISS most warehouse boxes")
    print("  4. This is just to test that everything works!")

    print("\n✓ For REAL box detection, you need:")
    print("  Option A: Roboflow pretrained (needs free API key)")
    print("            → python test_roboflow.py image.jpg API_KEY")
    print("  Option B: Train custom model (needs 100+ labeled images)")
    print("            → Follow GETTING_STARTED.md")

    print("\n💡 Next Steps:")
    print("  1. Get free Roboflow API key (takes 2 minutes)")
    print("     → https://roboflow.com")
    print("  2. Test with actual box detector:")
    print("     → python test_roboflow.py image.jpg YOUR_API_KEY")

    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("ERROR: Please provide an image path")
        print("\nUsage:")
        print("  python test_no_api.py path/to/image.jpg")
        print("  python test_no_api.py path/to/image.jpg 0.2  # custom confidence")
        sys.exit(1)

    image_path = sys.argv[1]

    # Get confidence threshold (optional)
    confidence = 0.25  # default
    if len(sys.argv) >= 3:
        try:
            confidence = float(sys.argv[2])
        except ValueError:
            print("Warning: Invalid confidence value, using default 0.25")

    test_box_detection_no_api(image_path, confidence)
