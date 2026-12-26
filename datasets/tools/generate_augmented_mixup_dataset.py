"""
Generate only datasets/static_augmentation_mixup; see generate_augmented_dataset.py.
"""
from generate_augmented_dataset import main

if __name__ == "__main__":
    main(kinds=("mixup",))
