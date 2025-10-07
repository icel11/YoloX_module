# Forked YoloX repo for testing

This repository is based on the code from https://github.com/Megvii-BaseDetection/YOLOX

## Modifications

### 1. Canny Edge Augmentation

A new data augmentation technique using the Canny edge detection filter has been added. It can be set up in training and inference from the Exp configuration.

#### Configuration Parameters

-   **Parameter**: `canny_thresholds_range_train` and `canny_thresholds_range_eval`
-   **Description**: Accepts a tuple of two floats `(min, max)` which define the range for a uniform distribution. The two thresholds for the Canny edge filter are sampled randomly from this range.
-   **Example**: If set to `(100, 200)`, the thresholds will be random values between 100 and 200.
-   **Disable**: To disable this augmentation, set the first value to zero, e.g., `(0, 0)`. This is the default behavior.

#### Modified Files

```
yolox/
├── data/
│   └── datasets/
│       └── mosaicdetection.py
│           - Adds canny_threshold_range variable for training in MosaicDetection's constructor
│           - Implements augmentation in __getitem__ to apply Canny edge filter
└── exp/
    └── yolox_base.py
        - Adds canny_threshold_range to transform config
        - Passes canny_threshold_range parameter to MosaicDetection's constructor
```

---

### 2. Extra Loss Experiment (Memory Bank for Domain Adaptation)

A modified training technique based on an extra loss between the embeddings of the training images and the embeddings of images in a memory bank. This extra loss is designed for domain adaptation use cases.

#### Configuration Parameters

-   **Parameter**: `memory_images_loss`, `memory_images`, and `memory_coordinates`
-   **Description**: `memory_images_loss` is a boolean flag that enables/disables the memory bank embedding loss during training. `memory_images` contains the list or array of image paths/data to be used in the memory bank for computing embedding similarities. `memory_coordinates` stores the coordinates associated with the memory images for spatial alignment during loss computation.
-   **Example**: Set `memory_images_loss=True`, `memory_images=['/path/to/img1.jpg', '/path/to/img2.jpg']`, and `memory_coordinates` as a tensor or list of bounding box coordinates corresponding to the memory images.
-   **Disable**: Set `memory_images_loss=False` (default) or use `memory_images=None` or `memory_images=[]` to disable the feature.

#### Modified Files

```
yolox/
├── core/
│   └── trainer.py
│       - Adds memory_images, memory_images_loss, and memory_coordinates to Trainer class
│       - Updates train_one_iter to include memory loss in loss function when memory_images_loss=True
│       - Comments out random resizing after iter
│       - Adds float casting for 'best_ap' and 'current_ap' in save_ckpt function
├── data/
│   ├── data_augment.py
│   │   - Adds preproc_coordinate function for coordinate preprocessing
│   └── datasets/
│       ├── coco_classes.py
│       │   - Adds new classes for custom datasets
│       ├── coco.py
│       │   - Adds 'removes_useless_info' parameter (optional flag)
│       │   - When using memory bank, keeps information normally removed
│       └── mosaicdetection.py
│           - (Already listed in Canny modification)
├── exp/
│   └── yolox_base.py
│       - Adds dataloader config with data_train_dir and data_val_dir parameters
│       - Adds memory_images_loss, memory_images, and memory_coordinates to training config
│       - Sets removes_useless_info=True for CocoDataset in get_dataset (training)
│       - Sets removes_useless_info=False for CocoDataset in get_eval_dataset (validation)
│       - Adds process_memory_images function (currently supports 640x640 images only)
└── models/
    └── yolox.py
        - Adds memory_embeddings, memory_coordinates, and embedding_loss_weights parameters to forward function
        - Updates loss function to incorporate memory embedding loss
        - Adds get_memory_embedding_loss function for computing memory bank similarity loss
```

