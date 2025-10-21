"""
Real-Time Box Detection Using Webcam

This script uses your laptop camera to detect objects in real-time.
No API key needed - uses YOLOv8 pretrained COCO model.

Press 'q' to quit
Press 's' to save current frame

Note: COCO doesn't have 'cardboard box' class, but will detect box-like objects
"""

from ultralytics import YOLO
import cv2
import os
from datetime import datetime

def webcam_detection(confidence=0.25, camera_index=0):
    """
    Real-time object detection using webcam.

    Args:
        confidence: Confidence threshold (0.0 to 1.0)
        camera_index: Camera index (0 for default webcam)
    """

    print("=" * 80)
    print("REAL-TIME WEBCAM BOX DETECTION")
    print("=" * 80)

    print("\nControls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  'c' - Toggle confidence display")
    print("-" * 80)

    print(f"\nConfidence Threshold: {confidence}")
    print("Camera: Opening default webcam...")

    # Load YOLOv8 model
    print("\nLoading YOLOv8 model...")
    print("(First time: downloads ~6MB)")
    model = YOLO('yolov8n.pt')
    print("✓ Model loaded!")

    # Open webcam
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("\n❌ ERROR: Cannot open webcam")
        print("\nTroubleshooting:")
        print("  1. Check if camera is being used by another app")
        print("  2. Try different camera index:")
        print("     python test_webcam.py --camera 1")
        print("  3. Check camera permissions")
        return

    # Get webcam properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    print(f"\n✓ Webcam opened successfully!")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print("\nStarting detection...")
    print("Press 'q' to quit")
    print("-" * 80)

    # Box-like classes to highlight
    box_like_classes = ['suitcase', 'backpack', 'handbag', 'book', 'bowl',
                        'vase', 'bottle', 'cup', 'laptop', 'keyboard']

    # Create results directory
    os.makedirs('results/webcam_captures', exist_ok=True)

    frame_count = 0
    show_conf = True

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_count += 1

        # Run detection (verbose=False for cleaner output during real-time)
        results = model(frame, conf=confidence, verbose=False)

        # Get detections
        detections = results[0].boxes
        num_detections = len(detections)
        num_box_like = 0

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Count box-like objects
        for box in detections:
            class_id = int(box.cls[0])
            class_name = results[0].names[class_id]
            if class_name in box_like_classes:
                num_box_like += 1

        # Add info overlay
        info_y = 30
        cv2.putText(annotated_frame, f"Frame: {frame_count}",
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(annotated_frame, f"Objects: {num_detections}",
                   (10, info_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if num_box_like > 0:
            cv2.putText(annotated_frame, f"Box-like: {num_box_like}",
                       (10, info_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Add controls info at bottom
        cv2.putText(annotated_frame, "Press 'q' to quit | 's' to save",
                   (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Display
        cv2.imshow('Warehouse Box Detection - Webcam', annotated_frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n\nQuitting...")
            break
        elif key == ord('s'):
            # Save current frame
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results/webcam_captures/capture_{timestamp}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"\n📸 Saved: {filename}")
        elif key == ord('c'):
            # Toggle confidence display
            show_conf = not show_conf
            print(f"\nConfidence display: {'ON' if show_conf else 'OFF'}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 80)
    print("SESSION SUMMARY")
    print("=" * 80)
    print(f"  Total Frames Processed: {frame_count}")
    print(f"  Captures Saved: results/webcam_captures/")
    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\nWhat you just saw:")
    print("  ✓ Real-time object detection works!")
    print("  ⚠️  COCO model doesn't specifically detect 'cardboard boxes'")
    print("\nFor actual warehouse box detection:")
    print("  1. Get Roboflow API key (trained on cardboard boxes)")
    print("     → python test_roboflow.py image.jpg API_KEY")
    print("  2. Or train custom model on YOUR boxes")
    print("     → See GETTING_STARTED.md")
    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Real-time webcam object detection')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (0.0-1.0, default: 0.25)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0 for built-in webcam)')

    args = parser.parse_args()

    webcam_detection(confidence=args.conf, camera_index=args.camera)
