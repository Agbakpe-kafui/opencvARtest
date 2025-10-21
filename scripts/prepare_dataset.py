"""
Dataset Preparation Script
This script helps organize your labeled images into train/val/test splits.

WHAT IT DOES:
- Takes all your images and labels from a single folder
- Randomly splits them into training (70%), validation (20%), and test (10%) sets
- Copies them to the correct folders for YOLOv8 training

WHEN TO USE:
- After you've labeled all your images
- When all images and labels are in one folder
- Before training the model
"""

import os
import shutil
import random
from pathlib import Path

def prepare_dataset(source_images_dir, source_labels_dir, output_dir, train_ratio=0.7, val_ratio=0.2):
    """
    Organize dataset into train/val/test splits.

    Args:
        source_images_dir: Folder containing all your images
        source_labels_dir: Folder containing all your label files (.txt)
        output_dir: Base directory for the organized dataset
        train_ratio: Proportion for training (default 0.7 = 70%)
        val_ratio: Proportion for validation (default 0.2 = 20%)
        # Test ratio is automatically calculated as 1 - train_ratio - val_ratio
    """

    print("=" * 60)
    print("WAREHOUSE BOX DETECTION - Dataset Preparation")
    print("=" * 60)

    # Create output directories if they don't exist
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(source_images_dir).glob(f'*{ext}'))
        image_files.extend(Path(source_images_dir).glob(f'*{ext.upper()}'))

    # Convert to list of filenames (without extension)
    image_names = [img.stem for img in image_files]

    print(f"\nFound {len(image_names)} images")

    if len(image_names) == 0:
        print(f"ERROR: No images found in {source_images_dir}")
        print("Please check that your images are in the correct folder")
        return

    # Check how many have corresponding labels
    label_files = list(Path(source_labels_dir).glob('*.txt'))
    label_names = [lbl.stem for lbl in label_files]

    # Only keep images that have labels
    paired_names = [name for name in image_names if name in label_names]

    print(f"Found {len(paired_names)} image-label pairs")
    print(f"WARNING: {len(image_names) - len(paired_names)} images don't have labels (will be skipped)")

    if len(paired_names) == 0:
        print("ERROR: No matching image-label pairs found!")
        print("Make sure your image files and label files have the same names")
        print("Example: image1.jpg should have image1.txt")
        return

    # Shuffle the data randomly
    random.shuffle(paired_names)

    # Calculate split sizes
    total = len(paired_names)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)

    # Split the data
    train_names = paired_names[:train_size]
    val_names = paired_names[train_size:train_size + val_size]
    test_names = paired_names[train_size + val_size:]

    print("\nDataset Split:")
    print(f"  Training:   {len(train_names)} images ({len(train_names)/total*100:.1f}%)")
    print(f"  Validation: {len(val_names)} images ({len(val_names)/total*100:.1f}%)")
    print(f"  Test:       {len(test_names)} images ({len(test_names)/total*100:.1f}%)")

    # Copy files to their respective folders
    def copy_files(names, split):
        print(f"\nCopying {split} files...")
        for name in names:
            # Find the image file (could have different extensions)
            img_file = None
            for ext in image_extensions:
                potential_file = Path(source_images_dir) / f"{name}{ext}"
                if potential_file.exists():
                    img_file = potential_file
                    break
                potential_file = Path(source_images_dir) / f"{name}{ext.upper()}"
                if potential_file.exists():
                    img_file = potential_file
                    break

            if img_file:
                # Copy image
                dest_img = os.path.join(output_dir, 'images', split, img_file.name)
                shutil.copy2(img_file, dest_img)

                # Copy label
                label_file = Path(source_labels_dir) / f"{name}.txt"
                dest_label = os.path.join(output_dir, 'labels', split, f"{name}.txt")
                shutil.copy2(label_file, dest_label)

    copy_files(train_names, 'train')
    copy_files(val_names, 'val')
    copy_files(test_names, 'test')

    print("\n" + "=" * 60)
    print("SUCCESS! Dataset prepared successfully!")
    print("=" * 60)
    print(f"\nYour organized dataset is in: {output_dir}")
    print("\nNext steps:")
    print("1. Check the data.yaml file and update paths if needed")
    print("2. Run: python scripts/train.py")
    print("=" * 60)


if __name__ == "__main__":
    # CONFIGURE THESE PATHS
    # Change these to match where your files are located

    SOURCE_IMAGES = "raw_data/images"  # Folder with all your images
    SOURCE_LABELS = "raw_data/labels"  # Folder with all your label .txt files
    OUTPUT_DIR = "dataset"              # Where to create the organized dataset

    # Check if source directories exist
    if not os.path.exists(SOURCE_IMAGES):
        print(f"ERROR: Source images directory not found: {SOURCE_IMAGES}")
        print("\nPlease either:")
        print("1. Create a 'raw_data/images' folder and put your images there")
        print("2. Edit this script and change SOURCE_IMAGES to your images folder")
        exit(1)

    if not os.path.exists(SOURCE_LABELS):
        print(f"ERROR: Source labels directory not found: {SOURCE_LABELS}")
        print("\nPlease either:")
        print("1. Create a 'raw_data/labels' folder and put your label files there")
        print("2. Edit this script and change SOURCE_LABELS to your labels folder")
        exit(1)

    # Run the preparation
    prepare_dataset(
        source_images_dir=SOURCE_IMAGES,
        source_labels_dir=SOURCE_LABELS,
        output_dir=OUTPUT_DIR,
        train_ratio=0.7,  # 70% for training
        val_ratio=0.2     # 20% for validation, remaining 10% for test
    )
