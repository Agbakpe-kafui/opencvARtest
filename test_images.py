"""
Test Box Detection on Images

This script detects objects in image files using YOLOv8 pretrained model.
No API key needed - works completely offline after first download.

You can test on:
- Single image
- Multiple images in a folder
- Sample images downloaded from the internet

Usage:
    python test_images.py path/to/image.jpg
    python test_images.py path/to/folder/
    python test_images.py --sample  # Downloads test images
"""

from ultralytics import YOLO
import sys
import os
from pathlib import Path
import urllib.request
import matplotlib.pyplot as plt
import cv2
from collections import Counter

def download_sample_images(output_dir='sample_images'):
    """
    Download sample images for testing.

    Args:
        output_dir: Directory to save sample images
    """
    print("=" * 80)
    print("DOWNLOADING SAMPLE IMAGES")
    print("=" * 80)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Sample images with boxes/box-like objects
    sample_urls = [
        ('https://ultralytics.com/images/bus.jpg', 'bus.jpg'),
        ('https://ultralytics.com/images/zidane.jpg', 'people.jpg'),
    ]

    print(f"\nDownloading {len(sample_urls)} sample images to '{output_dir}/'...\n")

    for url, filename in sample_urls:
        filepath = os.path.join(output_dir, filename)
        try:
            print(f"  Downloading {filename}...", end=' ')
            urllib.request.urlretrieve(url, filepath)
            print("✓")
        except Exception as e:
            print(f"✗ Failed: {e}")

    print(f"\n✓ Sample images saved to: {output_dir}/")
    print(f"\nNow run: python test_images.py {output_dir}/")
    print("=" * 80)

    return output_dir


def test_images(source, confidence=0.25, save_dir='results/image_detections'):
    """
    Test object detection on image(s).

    Args:
        source: Image file path or directory path
        confidence: Confidence threshold (0.0 to 1.0)
        save_dir: Directory to save results
    """

    print("=" * 80)
    print("IMAGE OBJECT DETECTION TEST")
    print("=" * 80)

    print("\nUsing YOLOv8 pretrained on COCO dataset")
    print("Detects 80 object classes including box-like objects")
    print("-" * 80)

    # Check if source exists
    if not os.path.exists(source):
        print(f"\n❌ ERROR: Path not found: {source}")
        print("\nUsage:")
        print("  python test_images.py path/to/image.jpg")
        print("  python test_images.py path/to/folder/")
        print("  python test_images.py --sample  # Download test images")
        return

    # Determine if single image or directory
    source_path = Path(source)
    if source_path.is_file():
        print(f"\nMode: Single Image")
        print(f"Image: {source}")
    elif source_path.is_dir():
        # Count images in directory
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        images = [f for f in source_path.iterdir()
                 if f.suffix.lower() in image_extensions]
        print(f"\nMode: Batch Processing")
        print(f"Directory: {source}")
        print(f"Images Found: {len(images)}")

        if len(images) == 0:
            print("\n❌ No images found in directory!")
            print(f"Supported formats: {', '.join(image_extensions)}")
            return
    else:
        print(f"\n❌ ERROR: Invalid path: {source}")
        return

    print(f"Confidence Threshold: {confidence}")
    print(f"Save Directory: {save_dir}")

    # Load YOLOv8 model
    print("\nLoading YOLOv8 model...")
    print("(First time: downloads ~6MB)")
    model = YOLO('yolov8n.pt')
    print("✓ Model loaded!")

    # Box-like classes to highlight
    box_like_classes = ['suitcase', 'backpack', 'handbag', 'book', 'bowl',
                        'vase', 'bottle', 'cup', 'laptop', 'keyboard', 'tv']

    print("\nRunning detection...")
    print("-" * 80)

    # Run detection
    results = model.predict(
        source=source,
        conf=confidence,
        save=True,
        project=save_dir,
        name='detections',
        exist_ok=True,
        verbose=True  # Show processing details
    )

    print("\n" + "=" * 80)
    print("DETECTION RESULTS")
    print("=" * 80)

    # Analyze results
    total_images = len(results)
    total_detections = 0
    total_box_like = 0
    images_with_boxes = 0

    for idx, result in enumerate(results, 1):
        boxes = result.boxes
        num_detections = len(boxes)
        total_detections += num_detections

        # Get image name
        img_name = Path(result.path).name

        if num_detections > 0:
            print(f"\n📷 Image {idx}/{total_images}: {img_name}")
            print(f"   Found {num_detections} object(s):")

            box_like_found = []
            other_objects = []

            # Categorize detections
            for box in boxes:
                class_id = int(box.cls[0])
                confidence_score = float(box.conf[0])
                class_name = result.names[class_id]

                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                width = int(x2 - x1)
                height = int(y2 - y1)

                detection_info = {
                    'class': class_name,
                    'confidence': confidence_score,
                    'size': (width, height),
                    'position': (int(x1), int(y1), int(x2), int(y2))
                }

                if class_name in box_like_classes:
                    box_like_found.append(detection_info)
                    total_box_like += 1
                else:
                    other_objects.append(detection_info)

            # Show box-like objects first
            if box_like_found:
                images_with_boxes += 1
                print(f"   📦 Box-like objects:")
                for det in box_like_found:
                    print(f"      • {det['class'].upper()} - {det['confidence']:.1%} "
                          f"({det['size'][0]}x{det['size'][1]}px)")

            # Show other objects
            if other_objects:
                print(f"   🔍 Other objects:")
                for det in other_objects:
                    print(f"      • {det['class']} - {det['confidence']:.1%}")
        else:
            print(f"\n📷 Image {idx}/{total_images}: {img_name}")
            print(f"   ❌ No objects detected")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Images Processed: {total_images}")
    print(f"  Total Detections: {total_detections}")
    print(f"  Box-like Objects: {total_box_like}")
    print(f"  Images with Box-like Objects: {images_with_boxes}")

    # Show where results are saved
    results_path = Path(save_dir) / 'detections'
    print(f"\n📁 Results saved to: {results_path}/")
    print("   - Annotated images with bounding boxes")
    print("   - labels/*.txt files with coordinates")

    print("\n" + "=" * 80)
    print("INTERPRETATION")
    print("=" * 80)

    if total_box_like > 0:
        print(f"\n✓ Found {total_box_like} box-like object(s)")
        print("  These might be actual boxes detected as similar objects")
    else:
        print("\n⚠️  No box-like objects detected")

    print("\n📌 Remember:")
    print("  • COCO model doesn't have 'cardboard box' class")
    print("  • It detects 80 common objects (suitcase, backpack, etc.)")
    print("  • For accurate box detection, you need:")
    print("    - Roboflow API (trained on cardboard boxes)")
    print("    - OR train custom model on your own images")

    print("\n💡 Next Steps:")
    print("  1. Try with your own warehouse images")
    print("  2. Get Roboflow API for actual box detection:")
    print("     → python test_roboflow.py image.jpg API_KEY")
    print("  3. Or train custom model:")
    print("     → See GETTING_STARTED.md")

    print("=" * 80)

    # Create visualizations
    create_visualizations(results, save_dir, total_images, total_detections,
                         total_box_like, images_with_boxes)


def create_visualizations(results, save_dir, total_images, total_detections,
                         total_box_like, images_with_boxes):
    """
    Create visual graphs and charts showing detection results.

    Args:
        results: Detection results from model
        save_dir: Directory to save visualizations
        total_images: Total number of images processed
        total_detections: Total objects detected
        total_box_like: Total box-like objects
        images_with_boxes: Number of images with box-like objects
    """

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    viz_dir = Path(save_dir) / 'visualizations'
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Collect data for visualizations
    all_classes = []
    all_confidences = []
    detections_per_image = []
    box_like_classes = ['suitcase', 'backpack', 'handbag', 'book', 'bowl',
                       'vase', 'bottle', 'cup', 'laptop', 'keyboard', 'tv']

    for result in results:
        num_detections_in_image = len(result.boxes)
        detections_per_image.append(num_detections_in_image)

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]

            all_classes.append(class_name)
            all_confidences.append(confidence)

    # 1. Create summary dashboard (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Object Detection Summary Dashboard', fontsize=20, fontweight='bold')

    # Top-left: Object count by class (bar chart)
    if all_classes:
        class_counts = Counter(all_classes)
        classes = list(class_counts.keys())
        counts = list(class_counts.values())

        # Highlight box-like objects
        colors = ['#FF6B6B' if cls in box_like_classes else '#4ECDC4'
                 for cls in classes]

        axes[0, 0].barh(classes, counts, color=colors)
        axes[0, 0].set_xlabel('Count', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Objects Detected by Class', fontsize=14, fontweight='bold')
        axes[0, 0].grid(axis='x', alpha=0.3)

        # Add count labels on bars
        for i, (cls, count) in enumerate(zip(classes, counts)):
            axes[0, 0].text(count + 0.1, i, str(count), va='center', fontweight='bold')
    else:
        axes[0, 0].text(0.5, 0.5, 'No objects detected',
                       ha='center', va='center', fontsize=14)
        axes[0, 0].set_title('Objects Detected by Class', fontsize=14, fontweight='bold')

    # Top-right: Overall statistics (pie chart)
    stats_data = [
        images_with_boxes,
        total_images - images_with_boxes
    ]
    stats_labels = [
        f'With Box-like Objects\n({images_with_boxes})',
        f'Without Box-like Objects\n({total_images - images_with_boxes})'
    ]
    colors_pie = ['#FF6B6B', '#95E1D3']

    axes[0, 1].pie(stats_data, labels=stats_labels, autopct='%1.1f%%',
                   colors=colors_pie, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    axes[0, 1].set_title('Images with Box-like Objects', fontsize=14, fontweight='bold')

    # Bottom-left: Confidence distribution (histogram)
    if all_confidences:
        axes[1, 0].hist(all_confidences, bins=20, color='#4ECDC4', edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(sum(all_confidences)/len(all_confidences),
                          color='red', linestyle='--', linewidth=2,
                          label=f'Mean: {sum(all_confidences)/len(all_confidences):.2f}')
        axes[1, 0].set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[1, 0].set_title('Detection Confidence Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No detections',
                       ha='center', va='center', fontsize=14)
        axes[1, 0].set_title('Detection Confidence Distribution', fontsize=14, fontweight='bold')

    # Bottom-right: Detections per image (bar chart)
    image_numbers = list(range(1, len(detections_per_image) + 1))
    axes[1, 1].bar(image_numbers, detections_per_image, color='#F38181', edgecolor='black')
    axes[1, 1].set_xlabel('Image Number', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Number of Objects', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Detections per Image', fontsize=14, fontweight='bold')
    axes[1, 1].grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, count in enumerate(detections_per_image):
        if count > 0:
            axes[1, 1].text(i + 1, count + 0.1, str(count),
                          ha='center', fontweight='bold')

    plt.tight_layout()
    dashboard_path = viz_dir / 'detection_dashboard.png'
    plt.savefig(dashboard_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Created dashboard: {dashboard_path}")

    # 2. Create side-by-side comparison for each image
    print("\nCreating individual image visualizations...")

    for idx, result in enumerate(results, 1):
        img_name = Path(result.path).name
        boxes = result.boxes

        if len(boxes) == 0:
            continue

        # Load original and annotated images
        original_img = cv2.imread(result.path)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

        annotated_img = result.plot()
        annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

        # Create figure with original and annotated side-by-side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

        # Original image
        ax1.imshow(original_img)
        ax1.set_title(f'Original: {img_name}', fontsize=14, fontweight='bold')
        ax1.axis('off')

        # Annotated image with detection info
        ax2.imshow(annotated_img)

        # Add detection summary as text
        detection_summary = f"Detected: {len(boxes)} objects\n"
        class_counts = Counter([result.names[int(box.cls[0])] for box in boxes])

        summary_text = "\n".join([f"• {cls}: {count}"
                                 for cls, count in class_counts.most_common()])
        detection_summary += summary_text

        # Add text box with detection info
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black', linewidth=2)
        ax2.text(0.02, 0.98, detection_summary, transform=ax2.transAxes,
                fontsize=12, verticalalignment='top', bbox=props, fontweight='bold')

        ax2.set_title(f'Detected: {img_name}', fontsize=14, fontweight='bold')
        ax2.axis('off')

        plt.tight_layout()
        comparison_path = viz_dir / f'comparison_{idx}_{img_name}'
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Image {idx}: {comparison_path.name}")

    print("\n" + "=" * 80)
    print("VISUALIZATIONS COMPLETE")
    print("=" * 80)
    print(f"\n📊 All visualizations saved to: {viz_dir}/")
    print("\nGenerated files:")
    print("  1. detection_dashboard.png - Summary of all detections")
    print("  2. comparison_*.png - Side-by-side for each image")
    print("\n💡 Open these images to see visual analysis of detections!")
    print("=" * 80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test object detection on images')
    parser.add_argument('source', nargs='?', default=None,
                       help='Image file or directory path')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (0.0-1.0, default: 0.25)')
    parser.add_argument('--sample', action='store_true',
                       help='Download sample images for testing')

    args = parser.parse_args()

    # Handle sample download
    if args.sample:
        sample_dir = download_sample_images()
        print(f"\n▶️  Run this command to test on samples:")
        print(f"   python test_images.py {sample_dir}/\n")
    elif args.source:
        test_images(args.source, confidence=args.conf)
    else:
        print("ERROR: Please provide an image path or use --sample")
        print("\nUsage:")
        print("  python test_images.py path/to/image.jpg")
        print("  python test_images.py path/to/folder/")
        print("  python test_images.py --sample  # Download test images first")
