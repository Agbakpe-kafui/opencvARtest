"""
YOLOv8 Detection Script - Use Your Trained Model

WHAT THIS SCRIPT DOES:
1. Loads your trained warehouse box detector model
2. Runs detection on images or video
3. Draws bounding boxes around detected boxes
4. Saves results with boxes highlighted

USE CASES:
- Test your model on new warehouse images
- Process video footage from warehouse cameras
- Batch process multiple images
- Get box coordinates for further processing
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path
import argparse


def detect_boxes(
    model_path,
    source,
    confidence_threshold=0.25,
    save_dir='results',
    show_labels=True,
    show_confidence=True,
    line_thickness=2
):
    """
    Detect boxes in images or video using trained YOLOv8 model.

    Args:
        model_path: Path to your trained model (.pt file)
        source: Input source - can be:
                - Path to image file: 'warehouse.jpg'
                - Path to video file: 'warehouse_video.mp4'
                - Directory of images: 'test_images/'
                - Webcam: 0 (for default camera)
        confidence_threshold: Minimum confidence to show detection (0.0 to 1.0)
                            - 0.25 = show detections model is 25%+ sure about
                            - Higher = fewer but more confident detections
                            - Lower = more detections but might include false positives
        save_dir: Where to save detection results
        show_labels: Show "box" label on detections
        show_confidence: Show confidence score on detections
        line_thickness: Thickness of bounding box lines
    """

    print("=" * 80)
    print("WAREHOUSE BOX DETECTION - Inference")
    print("=" * 80)

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\nERROR: Model not found at {model_path}")
        print("\nPlease either:")
        print("1. Train a model first: python scripts/train.py")
        print("2. Specify correct model path with --model flag")
        return

    # Check if source exists (if it's a file/directory)
    if isinstance(source, str) and source != '0':
        if not os.path.exists(source):
            print(f"\nERROR: Source not found: {source}")
            print("Please provide a valid image, video, or directory path")
            return

    print(f"\nLoading model: {model_path}")
    model = YOLO(model_path)
    print("✓ Model loaded successfully!")

    print(f"\nConfiguration:")
    print(f"  Source: {source}")
    print(f"  Confidence Threshold: {confidence_threshold}")
    print(f"  Save Directory: {save_dir}")
    print("-" * 80)

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    print("\nRunning detection...")
    print("(This may take a moment depending on image/video size)\n")

    # Run detection
    results = model.predict(
        source=source,
        conf=confidence_threshold,  # Confidence threshold
        save=True,                  # Save results
        project=save_dir,          # Save directory
        name='detections',         # Subfolder name
        exist_ok=True,             # Overwrite existing
        show_labels=show_labels,   # Show class labels
        show_conf=show_confidence, # Show confidence scores
        line_width=line_thickness, # Box line thickness
        save_txt=True,            # Save coordinates to .txt files
        save_conf=True            # Include confidence in .txt files
    )

    print("=" * 80)
    print("DETECTION COMPLETED!")
    print("=" * 80)

    # Analyze results
    total_boxes = 0
    processed_images = 0

    for result in results:
        processed_images += 1
        boxes = result.boxes
        num_boxes = len(boxes)
        total_boxes += num_boxes

        if num_boxes > 0:
            print(f"\n📦 Found {num_boxes} box(es) in {Path(result.path).name}")

            # Show details of each detection
            for i, box in enumerate(boxes, 1):
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # Box coordinates

                print(f"   Box {i}: Confidence={confidence:.2%} | "
                      f"Position: ({int(x1)}, {int(y1)}) to ({int(x2)}, {int(y2)})")
        else:
            print(f"\n❌ No boxes detected in {Path(result.path).name}")
            print(f"   (Try lowering --conf threshold if you think there should be boxes)")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Processed: {processed_images} image(s)")
    print(f"  Total Boxes Detected: {total_boxes}")
    print(f"  Average per image: {total_boxes/processed_images:.1f}")

    # Show where results are saved
    results_path = Path(save_dir) / 'detections'
    print(f"\n📁 Results saved to: {results_path}")
    print("\nGenerated files:")
    print("  - Images with bounding boxes drawn")
    print("  - labels/*.txt: Coordinates of detected boxes")
    print("    Format: class_id x_center y_center width height confidence")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\nIf detection quality is poor:")
    print("  - Lower confidence (--conf 0.1) to see more detections")
    print("  - Higher confidence (--conf 0.5) for only sure detections")
    print("  - Collect more training images with similar conditions")
    print("  - Retrain with more epochs")
    print("\nIf detection is good:")
    print("  - Use this model on your warehouse camera feed")
    print("  - Integrate into your inventory system")
    print("  - Process batch images from warehouse")
    print("=" * 80)


def detect_video_realtime(model_path, video_source=0, confidence_threshold=0.25):
    """
    Run real-time detection on video stream (webcam or video file).

    Args:
        model_path: Path to trained model
        video_source: Video file path or camera index (0 for default webcam)
        confidence_threshold: Minimum detection confidence
    """

    print("=" * 80)
    print("REAL-TIME BOX DETECTION")
    print("=" * 80)
    print("\nPress 'q' to quit")
    print("-" * 80)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {video_source}")
        return

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run detection
        results = model(frame, conf=confidence_threshold, verbose=False)

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Add info overlay
        num_boxes = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Boxes: {num_boxes} | Frame: {frame_count}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display
        cv2.imshow('Warehouse Box Detection', annotated_frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessed {frame_count} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Detect boxes using trained YOLOv8 model')

    parser.add_argument('--model', type=str,
                       default='models/warehouse_box_detector.pt',
                       help='Path to trained model')
    parser.add_argument('--source', type=str,
                       help='Image, video, directory, or camera (0)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--save-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--realtime', action='store_true',
                       help='Run real-time detection (for video/webcam)')
    parser.add_argument('--no-labels', action='store_true',
                       help='Hide class labels')
    parser.add_argument('--no-conf', action='store_true',
                       help='Hide confidence scores')
    parser.add_argument('--thickness', type=int, default=2,
                       help='Bounding box line thickness')

    args = parser.parse_args()

    # Check if source is provided
    if not args.source:
        print("ERROR: Please provide a source with --source")
        print("\nExamples:")
        print("  python scripts/detect.py --source image.jpg")
        print("  python scripts/detect.py --source video.mp4")
        print("  python scripts/detect.py --source test_images/")
        print("  python scripts/detect.py --source 0  # webcam")
        exit(1)

    # Convert '0' to integer for webcam
    source = args.source
    if source == '0':
        source = 0

    # Run real-time or batch detection
    if args.realtime or isinstance(source, int):
        detect_video_realtime(
            model_path=args.model,
            video_source=source,
            confidence_threshold=args.conf
        )
    else:
        detect_boxes(
            model_path=args.model,
            source=source,
            confidence_threshold=args.conf,
            save_dir=args.save_dir,
            show_labels=not args.no_labels,
            show_confidence=not args.no_conf,
            line_thickness=args.thickness
        )
