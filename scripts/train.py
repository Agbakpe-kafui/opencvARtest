"""
YOLOv8 Training Script for Warehouse Box Detection

WHAT THIS SCRIPT DOES:
1. Downloads a pretrained YOLOv8 model (already knows how to detect common objects)
2. Fine-tunes it on YOUR warehouse box images
3. Saves the best performing model

HOW IT WORKS:
- The model starts with general knowledge (trained on 1000s of images from the internet)
- It then learns the specific characteristics of YOUR warehouse boxes
- This is called "transfer learning" - much faster than training from scratch

WHAT TO EXPECT:
- Training will take time (30 mins to a few hours)
- You'll see progress bars and metrics
- The model improves with each "epoch" (one pass through all training data)
- Best model is automatically saved when validation performance is highest
"""

from ultralytics import YOLO
import os
from pathlib import Path

def train_warehouse_box_detector(
    data_yaml='data.yaml',
    model_size='n',  # n=nano (fastest), s=small, m=medium, l=large, x=xlarge (most accurate)
    epochs=50,       # How many times to go through the entire dataset
    batch_size=16,   # How many images to process at once
    img_size=640,    # Image size for training (640 is standard)
    patience=10      # Stop early if no improvement for this many epochs
):
    """
    Train YOLOv8 model for box detection.

    Args:
        data_yaml: Path to your data.yaml configuration file
        model_size: Model size - 'n' (fastest) to 'x' (most accurate)
        epochs: Number of training epochs (passes through dataset)
        batch_size: Number of images per batch (reduce if you get memory errors)
        img_size: Size to resize images (640x640 is standard)
        patience: Stop training if no improvement for this many epochs
    """

    print("=" * 80)
    print("WAREHOUSE BOX DETECTION - YOLOv8 Training")
    print("=" * 80)

    # Check if data.yaml exists
    if not os.path.exists(data_yaml):
        print(f"\nERROR: data.yaml not found at {data_yaml}")
        print("Please make sure you have:")
        print("1. Organized your dataset (run prepare_dataset.py)")
        print("2. Created data.yaml with correct paths")
        return

    print(f"\nConfiguration:")
    print(f"  Model Size: YOLOv8{model_size} ({get_model_info(model_size)})")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}x{img_size}")
    print(f"  Dataset Config: {data_yaml}")
    print("-" * 80)

    # Load a pretrained YOLOv8 model
    # This downloads the model weights if not already present
    model_name = f'yolov8{model_size}.pt'
    print(f"\nLoading pretrained model: {model_name}")
    print("(This will download ~6-50MB depending on model size)")

    model = YOLO(model_name)

    print("\nPretrained model loaded successfully!")
    print("This model already knows how to detect common objects from COCO dataset")
    print("Now we'll fine-tune it to detect YOUR warehouse boxes...\n")

    print("=" * 80)
    print("TRAINING STARTED")
    print("=" * 80)
    print("\nWhat you'll see:")
    print("  - Epoch: Current pass through the dataset")
    print("  - Loss: How wrong the model is (lower is better)")
    print("  - mAP (mean Average Precision): Detection accuracy (higher is better)")
    print("  - Precision: When model says 'box', how often is it correct?")
    print("  - Recall: Of all boxes in image, how many did model find?")
    print("\nTraining will take a while - grab a coffee! ☕")
    print("-" * 80 + "\n")

    # Train the model
    results = model.train(
        data=data_yaml,           # Path to dataset configuration
        epochs=epochs,            # Number of training cycles
        imgsz=img_size,          # Image size
        batch=batch_size,         # Batch size
        patience=patience,        # Early stopping patience
        save=True,               # Save checkpoints
        project='runs/detect',   # Where to save results
        name='warehouse_boxes',  # Experiment name
        exist_ok=True,           # Overwrite existing runs
        pretrained=True,         # Use pretrained weights
        verbose=True,            # Show detailed output

        # Data augmentation (automatically varies images to improve learning)
        # These are applied randomly during training:
        # - hsv_h: Vary hue (color)
        # - hsv_s: Vary saturation (color intensity)
        # - hsv_v: Vary value (brightness)
        # - degrees: Rotate images slightly
        # - translate: Shift images
        # - scale: Zoom in/out
        # - flipud: Flip vertically
        # - fliplr: Flip horizontally
        # - mosaic: Combine 4 images into one (helps learn from multiple examples)
    )

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)

    # Find where the best model was saved
    best_model_path = Path('runs/detect/warehouse_boxes/weights/best.pt')
    last_model_path = Path('runs/detect/warehouse_boxes/weights/last.pt')

    if best_model_path.exists():
        print(f"\n✓ Best model saved to: {best_model_path}")
        print(f"✓ Last model saved to: {last_model_path}")

        # Copy best model to models folder for easy access
        models_dir = Path('models')
        models_dir.mkdir(exist_ok=True)
        import shutil
        dest_path = models_dir / 'warehouse_box_detector.pt'
        shutil.copy2(best_model_path, dest_path)
        print(f"✓ Copied best model to: {dest_path}")

    # Show training results location
    results_dir = Path('runs/detect/warehouse_boxes')
    print(f"\nTraining results saved to: {results_dir}")
    print("\nGenerated files:")
    print(f"  - weights/best.pt: Best performing model")
    print(f"  - weights/last.pt: Most recent model")
    print(f"  - results.png: Training metrics graphs")
    print(f"  - confusion_matrix.png: Prediction accuracy visualization")
    print(f"  - val_batch*_pred.jpg: Example predictions on validation set")

    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("\n1. Check the results:")
    print(f"   Open: {results_dir}/results.png")
    print("   Look for decreasing loss and increasing mAP")
    print("\n2. Test your model:")
    print("   python scripts/detect.py --image path/to/test/image.jpg")
    print("\n3. If results aren't good:")
    print("   - Collect more diverse images")
    print("   - Check that labels are accurate")
    print("   - Try training for more epochs")
    print("   - Try a larger model size (e.g., 's' or 'm')")
    print("=" * 80)


def get_model_info(model_size):
    """Get information about model size."""
    info = {
        'n': 'Fastest, smallest, good for real-time',
        's': 'Small, fast, balanced',
        'm': 'Medium, good accuracy/speed tradeoff',
        'l': 'Large, higher accuracy, slower',
        'x': 'Extra large, highest accuracy, slowest'
    }
    return info.get(model_size, 'Unknown')


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train YOLOv8 for warehouse box detection')

    parser.add_argument('--data', type=str, default='data.yaml',
                      help='Path to data.yaml config file')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'],
                      help='Model size: n(fastest) s m l x(most accurate)')
    parser.add_argument('--epochs', type=int, default=50,
                      help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                      help='Batch size (reduce if you get memory errors)')
    parser.add_argument('--img-size', type=int, default=640,
                      help='Image size for training')
    parser.add_argument('--patience', type=int, default=10,
                      help='Early stopping patience')

    args = parser.parse_args()

    # Run training
    train_warehouse_box_detector(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        patience=args.patience
    )
