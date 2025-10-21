"""
Test Roboflow Pretrained Cardboard Box Detection Model

This uses a pretrained model from Roboflow Universe that's already trained
specifically on cardboard boxes! No training needed.

Model: "Cardboard box detection by AI"
- Trained on 1,463 cardboard box images
- Ready to detect warehouse boxes immediately
"""

from roboflow import Roboflow
import sys
import os
import cv2

def test_roboflow_box_detector(image_path, api_key=None, confidence=40):
    """
    Test Roboflow's pretrained cardboard box detector.

    Args:
        image_path: Path to image file
        api_key: Your Roboflow API key (get free at roboflow.com)
        confidence: Confidence threshold (0-100)
    """

    print("=" * 80)
    print("ROBOFLOW PRETRAINED CARDBOARD BOX DETECTOR")
    print("=" * 80)

    print("\nThis model is specifically trained to detect CARDBOARD BOXES!")
    print("Model: 'Cardboard box detection by AI'")
    print("Training: 1,463 cardboard box images")
    print("-" * 80)

    # Check if image exists
    if not os.path.exists(image_path):
        print(f"\nERROR: Image not found: {image_path}")
        print("\nUsage:")
        print("  python test_roboflow.py path/to/image.jpg YOUR_API_KEY")
        return

    # Check API key
    if not api_key:
        print("\n" + "=" * 80)
        print("ROBOFLOW API KEY NEEDED")
        print("=" * 80)
        print("\nTo use Roboflow models, you need a free API key:")
        print("\n1. Go to: https://roboflow.com")
        print("2. Sign up (free)")
        print("3. Go to Settings → Roboflow API")
        print("4. Copy your API key")
        print("\nThen run:")
        print(f"  python test_roboflow.py {image_path} YOUR_API_KEY")
        print("\nOR set environment variable:")
        print("  export ROBOFLOW_API_KEY=your_key_here")
        print(f"  python test_roboflow.py {image_path}")
        print("=" * 80)
        return

    print(f"\nImage: {image_path}")
    print(f"Confidence Threshold: {confidence}%")
    print("\nConnecting to Roboflow...")

    try:
        # Initialize Roboflow
        rf = Roboflow(api_key=api_key)
        print("✓ Connected to Roboflow")

        # Load the pretrained cardboard box detection model
        print("\nLoading pretrained cardboard box detection model...")
        print("(Model: ai-umx24/cardboard-box-detection-ru19a)")

        project = rf.workspace("ai-umx24").project("cardboard-box-detection-ru19a")
        model = project.version(2).model

        print("✓ Model loaded!")

        print("\nRunning detection...")
        print("-" * 80)

        # Run detection
        result = model.predict(image_path, confidence=confidence, overlap=30).json()

        print("\nDETECTION RESULTS")
        print("-" * 80)

        # Check predictions
        predictions = result.get('predictions', [])

        if len(predictions) == 0:
            print("\n❌ No cardboard boxes detected")
            print(f"\nTry lowering confidence threshold (current: {confidence}%)")
            print("Example: python test_roboflow.py image.jpg API_KEY 20")
        else:
            print(f"\n✓ Detected {len(predictions)} cardboard box(es):\n")

            # Show each detection
            for i, pred in enumerate(predictions, 1):
                class_name = pred.get('class', 'unknown')
                confidence_score = pred.get('confidence', 0)
                x = pred.get('x', 0)
                y = pred.get('y', 0)
                width = pred.get('width', 0)
                height = pred.get('height', 0)

                # Calculate bounding box corners
                x1 = int(x - width/2)
                y1 = int(y - height/2)
                x2 = int(x + width/2)
                y2 = int(y + height/2)

                print(f"  {i}. {class_name.upper()}")
                print(f"     Confidence: {confidence_score:.2%}")
                print(f"     Center: ({int(x)}, {int(y)})")
                print(f"     Size: {int(width)}x{int(height)} pixels")
                print(f"     Box: ({x1}, {y1}) to ({x2}, {y2})")
                print()

            # Save annotated image
            print("-" * 80)
            print("Saving annotated image...")

            # Save with Roboflow's visualization
            result_with_viz = model.predict(image_path, confidence=confidence, overlap=30)
            output_path = "results/roboflow_detection.jpg"
            os.makedirs("results", exist_ok=True)
            result_with_viz.save(output_path)

            print(f"✓ Saved to: {output_path}")

        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"  Model: Roboflow Cardboard Box Detector")
        print(f"  Image: {image_path}")
        print(f"  Boxes Found: {len(predictions)}")
        print(f"  Confidence: {confidence}%")

        if len(predictions) > 0:
            print(f"\n📁 Annotated image saved to: {output_path}")

        print("\n" + "=" * 80)
        print("NEXT STEPS")
        print("=" * 80)

        if len(predictions) > 0:
            print("\n✓ Model works! Options:")
            print("  1. Use this model directly (via Roboflow API)")
            print("  2. Download model weights for offline use")
            print("  3. Fine-tune on YOUR specific boxes for better accuracy")
        else:
            print("\nModel didn't detect boxes. Options:")
            print("  1. Lower confidence threshold")
            print("  2. Try different warehouse images")
            print("  3. Train custom model on your specific boxes")

        print("\nRoboflow API Usage:")
        print("  - Free tier: Limited API calls/month")
        print("  - Can download model for local inference (unlimited)")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("\nCommon issues:")
        print("  - Invalid API key")
        print("  - No internet connection")
        print("  - Roboflow service down")
        print("\nCheck your API key and internet connection")


if __name__ == "__main__":
    # Get arguments
    if len(sys.argv) < 2:
        print("ERROR: Please provide an image path")
        print("\nUsage:")
        print("  python test_roboflow.py path/to/image.jpg YOUR_API_KEY")
        print("\nOR set environment variable:")
        print("  export ROBOFLOW_API_KEY=your_key_here")
        print("  python test_roboflow.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    # Get API key from argument or environment variable
    api_key = None
    if len(sys.argv) >= 3:
        api_key = sys.argv[2]
    else:
        api_key = os.environ.get('ROBOFLOW_API_KEY')

    # Get confidence threshold (optional)
    confidence = 40  # default
    if len(sys.argv) >= 4:
        try:
            confidence = int(sys.argv[3])
        except ValueError:
            print("Warning: Invalid confidence value, using default 40")

    test_roboflow_box_detector(image_path, api_key, confidence)
