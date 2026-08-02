# ECGR 4106 Final Project

## Large-Scale Bird Species Classification with ResNet-50 and Swin Transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adomin10-prog/ECGR4106-Final-Project/blob/main/ECGR4106_Final_Project_LaSBiRD_ResNet_vs_Swin_ALL_v3%281%29.ipynb)

[View the executed notebook on GitHub](https://github.com/adomin10-prog/ECGR4106-Final-Project/blob/main/ECGR4106_Final_Project_LaSBiRD_ResNet_vs_Swin_ALL_v3%281%29.ipynb)

---

# Requirements

```python
!apt-get update -qq
!apt-get install -y -qq p7zip-full
!pip install -q huggingface_hub onnx onnxruntime scikit-learn pandas matplotlib pillow tqdm
```

```text
W: Skipping acquire of configured file 'main/source/Sources' as repository 'https://r2u.stat.illinois.edu/ubuntu jammy InRelease' does not seem to provide it (sources.list entry misspelt?)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 19.1/19.1 MB 140.3 MB/s eta 0:00:00
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 19.2/19.2 MB 133.9 MB/s eta 0:00:00
```

# Imports and Setup

```python
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
from collections import defaultdict
import json
import math
import os
import random
import shutil
import subprocess
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    ResNet50_Weights,
    Swin_T_Weights,
    resnet50,
    swin_t,
)
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download

SEED = 42
TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
EPOCHS = 5
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.10
EARLY_STOPPING_PATIENCE = 2

LOCAL_DATASET_ROOT = Path("/content/LaSBiRD")
DRIVE_ROOT = Path("/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_Project")
DRIVE_DATASET_ROOT = DRIVE_ROOT / "LaSBiRD"
ARCHIVE_ROOT = Path("/content/LaSBiRD_archives")
CHECKPOINT_ROOT = DRIVE_ROOT / "checkpoints"
EXPORT_ROOT = DRIVE_ROOT / "edge_export"

DATASET_ROOT = LOCAL_DATASET_ROOT

CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Drive output:", DRIVE_ROOT)
```

```text
Mounted at /content/drive
Device: cuda
GPU: NVIDIA A100-SXM4-40GB
Drive output: /content/drive/MyDrive/ECGR4106/LaSBiRD_Final_Project
```

# Dataset Download

```python
DATASET_PARTS = [
    "LaSBiRD dataset_2.7z.001",
    "LaSBiRD dataset_2.7z.002",
    "LaSBiRD dataset_2.7z.003",
    "LaSBiRD dataset_2.7z.004",
]

SECOND_ARCHIVE = "LaSBiRD_2.zip"

def dataset_has_images(root):
    root = Path(root)

    if not root.exists():
        return False

    for current_root, _, filenames in os.walk(root):
        for filename in filenames:
            if Path(filename).suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
            }:
                return True

    return False

def find_existing_dataset():
    candidates = [
        LOCAL_DATASET_ROOT,
        DRIVE_DATASET_ROOT,
    ]

    for candidate in candidates:
        if dataset_has_images(candidate):
            return candidate

    return None

existing_dataset = find_existing_dataset()

if existing_dataset is not None:
    DATASET_ROOT = existing_dataset

    print("Existing LaSBiRD dataset found.")
    print("Skipping download and extraction.")
    print("Dataset path:", DATASET_ROOT)

else:
    DATASET_ROOT = LOCAL_DATASET_ROOT

    total_bytes, used_bytes, free_bytes = shutil.disk_usage("/content")
    free_gb = free_bytes / (1024 ** 3)
    minimum_free_gb = 100

    print(f"Available Colab storage: {free_gb:.1f} GB")

    if free_gb < minimum_free_gb:
        raise RuntimeError(
            "LaSBiRD was not found in /content or Google Drive, and "
            f"only {free_gb:.1f} GB is available. The full dataset "
            "cannot be downloaded and extracted safely in this runtime. "
            "Upload or mount an already-extracted LaSBiRD folder, then "
            "set DRIVE_DATASET_ROOT to that folder and rerun this cell."
        )

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    multipart_paths = []

    for filename in DATASET_PARTS:
        print("Downloading:", filename)

        downloaded_path = hf_hub_download(
            repo_id="eljaimifatima/LaSBiRD",
            repo_type="dataset",
            filename=filename,
            local_dir=ARCHIVE_ROOT,
            force_download=False,
        )

        multipart_paths.append(Path(downloaded_path))

    print("Extracting the multipart LaSBiRD archive...")

    subprocess.run(
        [
            "7z",
            "x",
            str(multipart_paths[0]),
            f"-o{DATASET_ROOT}",
            "-y",
        ],
        check=True,
    )

    for archive_path in multipart_paths:
        if archive_path.exists():
            archive_path.unlink()

    print("Downloading:", SECOND_ARCHIVE)

    second_archive_path = Path(
        hf_hub_download(
            repo_id="eljaimifatima/LaSBiRD",
            repo_type="dataset",
            filename=SECOND_ARCHIVE,
            local_dir=ARCHIVE_ROOT,
            force_download=False,
        )
    )

    print("Extracting the second LaSBiRD archive...")

    subprocess.run(
        [
            "7z",
            "x",
            str(second_archive_path),
            f"-o{DATASET_ROOT}",
            "-y",
        ],
        check=True,
    )

    if second_archive_path.exists():
        second_archive_path.unlink()

    shutil.rmtree(ARCHIVE_ROOT, ignore_errors=True)

    if not dataset_has_images(DATASET_ROOT):
        raise RuntimeError(
            "Extraction finished, but no image files were found."
        )

    print("Dataset download and extraction completed.")
    print("Dataset path:", DATASET_ROOT)
```

```text
Available Colab storage: 188.7 GB
Downloading: LaSBiRD dataset_2.7z.001
```

```text
LaSBiRD dataset_2.7z.001: reconstructing file:   0%|          |  0.00B / 8.52GB
```

```text
LaSBiRD dataset_2.7z.001: downloading bytes:           |  0.00B
```

```text
Downloading: LaSBiRD dataset_2.7z.002
```

```text
LaSBiRD dataset_2.7z.002: reconstructing file:   0%|          |  0.00B / 8.52GB
```

```text
LaSBiRD dataset_2.7z.002: downloading bytes:           |  0.00B
```

```text
Downloading: LaSBiRD dataset_2.7z.003
```

```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

```text
LaSBiRD dataset_2.7z.003: reconstructing file:   0%|          |  0.00B / 8.52GB
```

```text
LaSBiRD dataset_2.7z.003: downloading bytes:           |  0.00B
```

```text
Downloading: LaSBiRD dataset_2.7z.004
```

```text
LaSBiRD dataset_2.7z.004: reconstructing file:   0%|          |  0.00B / 5.71GB
```

```text
LaSBiRD dataset_2.7z.004: downloading bytes:           |  0.00B
```

```text
Extracting the multipart LaSBiRD archive...
Downloading: LaSBiRD_2.zip
```

```text
LaSBiRD_2.zip: reconstructing file:   0%|          |  0.00B / 35.7GB
```

```text
LaSBiRD_2.zip: downloading bytes:           |  0.00B
```

```text
Extracting the second LaSBiRD archive...
Dataset download and extraction completed.
Dataset path: /content/LaSBiRD
```

# Dataset Preparation - All LaSBiRD Species

```python
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def discover_species_images(root):
    species_images = defaultdict(list)

    for current_root, _, filenames in tqdm(
        os.walk(root),
        desc="Scanning LaSBiRD",
    ):
        image_names = [
            filename
            for filename in filenames
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not image_names:
            continue

        current_path = Path(current_root)
        species_name = current_path.name

        species_images[species_name].extend(
            current_path / filename
            for filename in image_names
        )

    return dict(species_images)

species_images = discover_species_images(DATASET_ROOT)

species_counts = pd.DataFrame(
    {
        "species": list(species_images.keys()),
        "count": [len(paths) for paths in species_images.values()],
    }
).sort_values("count", ascending=False).reset_index(drop=True)

display(species_counts.head(20))
print("Discovered species:", len(species_counts))
print("Total images discovered:", f"{species_counts['count'].sum():,}")
print("Minimum images in a species:", int(species_counts["count"].min()))
print("Maximum images in a species:", int(species_counts["count"].max()))
print("Median images per species:", float(species_counts["count"].median()))
```

```text
Scanning LaSBiRD: 0it [00:00, ?it/s]
```


  <div id="df-22f53bca-0196-4ccb-b1e6-9163e47c995f" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>species</th>
      <th>count</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Eurasian Collared Dove</td>
      <td>3080</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Green Heron</td>
      <td>3031</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Black-crowned Night Heron</td>
      <td>2980</td>
    </tr>
    <tr>
      <th>3</th>
      <td>African Fish Eagle</td>
      <td>2955</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Black Kite</td>
      <td>2952</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Great Blue Heron</td>
      <td>2937</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Black-winged Stilt</td>
      <td>2934</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Common Wood Pigeon</td>
      <td>2930</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Black-bellied Whistling Duck</td>
      <td>2849</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Carrion Crow</td>
      <td>2844</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Black-necked Stilt</td>
      <td>2825</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Blue Rock Thrush</td>
      <td>2799</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Gray Crowned Crane</td>
      <td>2781</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Common Chiffchaff</td>
      <td>2766</td>
    </tr>
    <tr>
      <th>14</th>
      <td>European Turtle Dove</td>
      <td>2755</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Eurasian Jay</td>
      <td>2720</td>
    </tr>
    <tr>
      <th>16</th>
      <td>Black Oystercatcher</td>
      <td>2706</td>
    </tr>
    <tr>
      <th>17</th>
      <td>Carolina Wren</td>
      <td>2686</td>
    </tr>
    <tr>
      <th>18</th>
      <td>European Goldfinch</td>
      <td>2667</td>
    </tr>
    <tr>
      <th>19</th>
      <td>European Stonechat</td>
      <td>2660</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-22f53bca-0196-4ccb-b1e6-9163e47c995f')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-22f53bca-0196-4ccb-b1e6-9163e47c995f button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-22f53bca-0196-4ccb-b1e6-9163e47c995f');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>


```text
Discovered species: 6106
Total images discovered: 343,331
Minimum images in a species: 1
Maximum images in a species: 3080
Median images per species: 10.0
```

```python
if species_counts.empty:
    raise RuntimeError("No species folders were discovered.")

rng = random.Random(SEED)
rows = []

all_species = sorted(species_images.keys())
class_to_idx = {
    species: index
    for index, species in enumerate(all_species)
}
idx_to_class = {
    index: species
    for species, index in class_to_idx.items()
}

for species in tqdm(all_species, desc="Building train/val/test manifest"):
    label = class_to_idx[species]
    paths = list(species_images[species])
    rng.shuffle(paths)

    count = len(paths)

    if count >= 3:
        train_count = max(1, int(count * TRAIN_FRACTION))
        val_count = max(1, int(count * VAL_FRACTION))

        if train_count + val_count >= count:
            train_count = count - 2
            val_count = 1

        test_count = count - train_count - val_count
    elif count == 2:
        train_count = 1
        val_count = 0
        test_count = 1
    else:
        train_count = 1
        val_count = 0
        test_count = 0

    for index, path in enumerate(paths):
        if index < train_count:
            split = "train"
        elif index < train_count + val_count:
            split = "val"
        else:
            split = "test"

        rows.append(
            {
                "path": str(path),
                "species": species,
                "label": label,
                "split": split,
            }
        )

manifest = pd.DataFrame(rows)
NUM_CLASSES = len(class_to_idx)

display(manifest.groupby("split").size().rename("images").to_frame())
print("Species:", NUM_CLASSES)
print("Images:", f"{len(manifest):,}")
print("Training images:", f"{(manifest['split'] == 'train').sum():,}")
print("Validation images:", f"{(manifest['split'] == 'val').sum():,}")
print("Test images:", f"{(manifest['split'] == 'test').sum():,}")
```

```text
Building train/val/test manifest:   0%|          | 0/6106 [00:00<?, ?it/s]
```


  <div id="df-f114b9ab-32b7-4502-956e-1f0d38115c08" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>images</th>
    </tr>
    <tr>
      <th>split</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>test</th>
      <td>35209</td>
    </tr>
    <tr>
      <th>train</th>
      <td>273865</td>
    </tr>
    <tr>
      <th>val</th>
      <td>34257</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-f114b9ab-32b7-4502-956e-1f0d38115c08')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-f114b9ab-32b7-4502-956e-1f0d38115c08 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-f114b9ab-32b7-4502-956e-1f0d38115c08');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>


```text
Species: 6106
Images: 343,331
Training images: 273,865
Validation images: 34,257
Test images: 35,209
```

# Helper Functions

```python
from PIL import ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True

train_transform = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.70, 1.0),
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.20,
            hue=0.05,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

class BirdDataset(Dataset):
    def __init__(
        self,
        dataframe,
        transform,
        max_retries=10,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.max_retries = max_retries
        self.label_to_indices = defaultdict(list)

        for index, label in enumerate(
            self.dataframe["label"].tolist()
        ):
            self.label_to_indices[int(label)].append(index)

    def __len__(self):
        return len(self.dataframe)

    def _load_image(self, index):
        row = self.dataframe.iloc[index]

        with Image.open(row["path"]) as image:
            image = image.convert("RGB")

        return image, int(row["label"])

    def __getitem__(self, index):
        original_label = int(
            self.dataframe.iloc[index]["label"]
        )
        current_index = index

        for _ in range(self.max_retries):
            try:
                image, label = self._load_image(current_index)

                if self.transform is not None:
                    image = self.transform(image)

                return image, label

            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
                SyntaxError,
            ):
                replacement_indices = (
                    self.label_to_indices[original_label]
                )

                if len(replacement_indices) <= 1:
                    break

                current_index = random.choice(
                    replacement_indices
                )

        raise RuntimeError(
            "Unable to load a valid image after "
            f"{self.max_retries} attempts for "
            f"class {original_label}."
        )

train_dataset = BirdDataset(
    manifest[manifest["split"] == "train"],
    train_transform,
)

val_dataset = BirdDataset(
    manifest[manifest["split"] == "val"],
    eval_transform,
)

test_dataset = BirdDataset(
    manifest[manifest["split"] == "test"],
    eval_transform,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0,
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))
```

```text
Training images: 273865
Validation images: 34257
Test images: 35209
```

```python
def build_model(model_name, num_classes):
    if model_name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "swin_t":
        model = swin_t(weights=Swin_T_Weights.DEFAULT)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    raise ValueError(model_name)

def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())

def topk_correct(logits, targets, k):
    k = min(k, logits.shape[1])
    predictions = logits.topk(k, dim=1).indices
    return predictions.eq(targets.unsqueeze(1)).any(dim=1).sum().item()

def evaluate_model(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0
    all_targets = []
    all_predictions = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            top1_correct += topk_correct(logits, targets, 1)
            top5_correct += topk_correct(logits, targets, 5)
            total += batch_size

            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": total_loss / total,
        "top1": top1_correct / total,
        "top5": top5_correct / total,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }
```

```python
def train_model(model, model_name):
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda",
    )

    best_val_loss = float("inf")
    best_val_accuracy = -1.0
    best_val_loss_epoch = 0
    best_val_accuracy_epoch = 0
    patience = 0
    history = []

    best_loss_path = CHECKPOINT_ROOT / f"{model_name}_best_val_loss.pt"
    best_accuracy_path = CHECKPOINT_ROOT / f"{model_name}_best_val_accuracy.pt"

    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        progress = tqdm(
            train_loader,
            desc=f"{model_name} Epoch {epoch}/{EPOCHS}",
            leave=False,
        )

        for images, targets in progress:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = targets.size(0)
            train_loss += loss.item() * batch_size
            train_correct += topk_correct(logits, targets, 1)
            train_total += batch_size

            progress.set_postfix(
                loss=f"{train_loss / train_total:.4f}",
                accuracy=f"{train_correct / train_total:.4f}",
            )

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
        )

        generalization_gap = train_accuracy - val_metrics["top1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_top1": train_accuracy,
                "val_loss": val_metrics["loss"],
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_f1": val_metrics["macro_f1"],
                "generalization_gap": generalization_gap,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss {train_loss:.4f} | "
            f"Train Top-1 {train_accuracy:.4f} | "
            f"Val Loss {val_metrics['loss']:.4f} | "
            f"Val Top-1 {val_metrics['top1']:.4f} | "
            f"Val Top-5 {val_metrics['top5']:.4f} | "
            f"Gap {generalization_gap:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_loss_epoch = epoch
            patience = 0
            torch.save(model.state_dict(), best_loss_path)
        else:
            patience += 1

        if val_metrics["top1"] > best_val_accuracy:
            best_val_accuracy = val_metrics["top1"]
            best_val_accuracy_epoch = epoch
            torch.save(model.state_dict(), best_accuracy_path)

        scheduler.step()

        if patience >= EARLY_STOPPING_PATIENCE:
            print("Early stopping.")
            break

    training_seconds = time.perf_counter() - start_time

    history = pd.DataFrame(history)

    result = {
        "model": model_name,
        "parameters": count_parameters(model),
        "training_seconds": training_seconds,
        "best_val_loss": best_val_loss,
        "best_val_loss_epoch": best_val_loss_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_accuracy_epoch": best_val_accuracy_epoch,
        "best_val_loss_checkpoint": str(best_loss_path),
        "best_val_accuracy_checkpoint": str(best_accuracy_path),
    }

    return model, history, result
```

```python
def load_best_model(model_name):
    model = build_model(model_name, NUM_CLASSES)
    checkpoint = CHECKPOINT_ROOT / f"{model_name}_best_val_loss.pt"
    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE,
            weights_only=True,
        )
    )
    return model.to(DEVICE)

def evaluate_test_checkpoint(model_name):
    model = load_best_model(model_name)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )
    metrics = evaluate_model(model, test_loader, criterion)
    metrics["model"] = model_name
    metrics["parameters"] = count_parameters(model)
    return metrics

def export_onnx_model(model_name):
    model = load_best_model(model_name).cpu().eval()

    dummy = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    output_path = EXPORT_ROOT / f"{model_name}.onnx"

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["images"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )

    return output_path
```

# Plot Functions

```python
def plot_training_history(history, model_name):
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Training Loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"{model_name} Loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["train_top1"], label="Training Top-1")
    plt.plot(history["epoch"], history["val_top1"], label="Validation Top-1")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} Accuracy")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["generalization_gap"])
    plt.xlabel("Epoch")
    plt.ylabel("Training Accuracy - Validation Accuracy")
    plt.title(f"{model_name} Generalization Gap")
    plt.grid(alpha=0.25)
    plt.show()

def plot_model_comparison(comparison):
    metrics = comparison.set_index("model")[
        ["test_top1", "test_top5", "test_macro_f1"]
    ]

    metrics.plot(kind="bar", figsize=(9, 5))
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Final Test Metrics")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)
    plt.show()
```

# Problem 1 - ResNet-50 Model and Training

```python
resnet50_model = build_model("resnet50", NUM_CLASSES)

print(resnet50_model.__class__.__name__)
print("Parameters:", f"{count_parameters(resnet50_model):,}")

resnet50_model, resnet50_history, resnet50_training_result = train_model(
    resnet50_model,
    "resnet50",
)
```

```text
Downloading: "https://download.pytorch.org/models/resnet50-11ad3fa6.pth" to /root/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth
```

```text
100%|██████████| 97.8M/97.8M [00:00<00:00, 199MB/s]
```

```text
ResNet
Parameters: 36,019,226
```

```text
resnet50 Epoch 1/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 01 | Train Loss 3.3567 | Train Top-1 0.6106 | Val Loss 2.6140 | Val Top-1 0.7176 | Val Top-5 0.8470 | Gap -0.1070
```

```text
resnet50 Epoch 2/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 02 | Train Loss 2.3525 | Train Top-1 0.7520 | Val Loss 2.3293 | Val Top-1 0.7711 | Val Top-5 0.8902 | Gap -0.0190
```

```text
resnet50 Epoch 3/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 03 | Train Loss 1.9959 | Train Top-1 0.8257 | Val Loss 2.1701 | Val Top-1 0.8013 | Val Top-5 0.9120 | Gap 0.0244
```

```text
resnet50 Epoch 4/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 04 | Train Loss 1.7692 | Train Top-1 0.8781 | Val Loss 2.0715 | Val Top-1 0.8212 | Val Top-5 0.9228 | Gap 0.0568
```

```text
resnet50 Epoch 5/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 05 | Train Loss 1.6314 | Train Top-1 0.9123 | Val Loss 2.0135 | Val Top-1 0.8334 | Val Top-5 0.9275 | Gap 0.0788
```

# ResNet-50 Results

```python
display(pd.DataFrame([resnet50_training_result]))
display(resnet50_history.tail())
```


  <div id="df-83b60d49-bea0-451a-803d-af01b11ca21d" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>parameters</th>
      <th>training_seconds</th>
      <th>best_val_loss</th>
      <th>best_val_loss_epoch</th>
      <th>best_val_accuracy</th>
      <th>best_val_accuracy_epoch</th>
      <th>best_val_loss_checkpoint</th>
      <th>best_val_accuracy_checkpoint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>resnet50</td>
      <td>36019226</td>
      <td>6948.339509</td>
      <td>2.013523</td>
      <td>5</td>
      <td>0.833436</td>
      <td>5</td>
      <td>/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_...</td>
      <td>/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_...</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-83b60d49-bea0-451a-803d-af01b11ca21d')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-83b60d49-bea0-451a-803d-af01b11ca21d button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-83b60d49-bea0-451a-803d-af01b11ca21d');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>



  <div id="df-b6e8c4db-15b1-48a9-b3d5-399f4f5c23b6" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>epoch</th>
      <th>train_loss</th>
      <th>train_top1</th>
      <th>val_loss</th>
      <th>val_top1</th>
      <th>val_top5</th>
      <th>val_macro_precision</th>
      <th>val_macro_recall</th>
      <th>val_macro_f1</th>
      <th>generalization_gap</th>
      <th>learning_rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3.356726</td>
      <td>0.610582</td>
      <td>2.614041</td>
      <td>0.717605</td>
      <td>0.846980</td>
      <td>0.113568</td>
      <td>0.134814</td>
      <td>0.116819</td>
      <td>-0.107023</td>
      <td>0.000300</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>2.352538</td>
      <td>0.752038</td>
      <td>2.329333</td>
      <td>0.771054</td>
      <td>0.890154</td>
      <td>0.260857</td>
      <td>0.304002</td>
      <td>0.270840</td>
      <td>-0.019016</td>
      <td>0.000271</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>1.995940</td>
      <td>0.825702</td>
      <td>2.170086</td>
      <td>0.801325</td>
      <td>0.911960</td>
      <td>0.335062</td>
      <td>0.388140</td>
      <td>0.348845</td>
      <td>0.024377</td>
      <td>0.000196</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>1.769237</td>
      <td>0.878053</td>
      <td>2.071532</td>
      <td>0.821204</td>
      <td>0.922848</td>
      <td>0.385348</td>
      <td>0.442022</td>
      <td>0.401574</td>
      <td>0.056849</td>
      <td>0.000104</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>1.631418</td>
      <td>0.912274</td>
      <td>2.013523</td>
      <td>0.833436</td>
      <td>0.927460</td>
      <td>0.413187</td>
      <td>0.465451</td>
      <td>0.428410</td>
      <td>0.078839</td>
      <td>0.000029</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-b6e8c4db-15b1-48a9-b3d5-399f4f5c23b6')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-b6e8c4db-15b1-48a9-b3d5-399f4f5c23b6 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-b6e8c4db-15b1-48a9-b3d5-399f4f5c23b6');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>


# ResNet-50 Plots

```python
plot_training_history(
    resnet50_history,
    "ResNet-50",
)
```

![Notebook output](README_assets/cell_021_output_00.png)

![Notebook output](README_assets/cell_021_output_01.png)

![Notebook output](README_assets/cell_021_output_02.png)

# Swin Transformer Tiny Model and Training

```python
swin_t_model = build_model("swin_t", NUM_CLASSES)

print(swin_t_model.__class__.__name__)
print("Parameters:", f"{count_parameters(swin_t_model):,}")

swin_t_model, swin_t_history, swin_t_training_result = train_model(
    swin_t_model,
    "swin_t",
)
```

```text
Downloading: "https://download.pytorch.org/models/swin_t-704ceda3.pth" to /root/.cache/torch/hub/checkpoints/swin_t-704ceda3.pth
```

```text
100%|██████████| 108M/108M [00:00<00:00, 242MB/s]
```

```text
SwinTransformer
Parameters: 32,214,868
```

```text
swin_t Epoch 1/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 01 | Train Loss 3.3446 | Train Top-1 0.5976 | Val Loss 2.6647 | Val Top-1 0.7038 | Val Top-5 0.8352 | Gap -0.1062
```

```text
swin_t Epoch 2/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 02 | Train Loss 2.6158 | Train Top-1 0.7033 | Val Loss 2.4169 | Val Top-1 0.7450 | Val Top-5 0.8713 | Gap -0.0417
```

```text
swin_t Epoch 3/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 03 | Train Loss 2.2435 | Train Top-1 0.7719 | Val Loss 2.2166 | Val Top-1 0.7878 | Val Top-5 0.9031 | Gap -0.0159
```

```text
swin_t Epoch 4/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 04 | Train Loss 1.9466 | Train Top-1 0.8372 | Val Loss 2.0664 | Val Top-1 0.8218 | Val Top-5 0.9230 | Gap 0.0154
```

```text
swin_t Epoch 5/5:   0%|          | 0/8559 [00:00<?, ?it/s]
```

```text
Epoch 05 | Train Loss 1.7464 | Train Top-1 0.8850 | Val Loss 1.9801 | Val Top-1 0.8409 | Val Top-5 0.9325 | Gap 0.0442
```

# Swin Transformer Tiny Results

```python
display(pd.DataFrame([swin_t_training_result]))
display(swin_t_history.tail())
```


  <div id="df-4951c842-0bff-4e68-acc5-716a31e903d9" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>parameters</th>
      <th>training_seconds</th>
      <th>best_val_loss</th>
      <th>best_val_loss_epoch</th>
      <th>best_val_accuracy</th>
      <th>best_val_accuracy_epoch</th>
      <th>best_val_loss_checkpoint</th>
      <th>best_val_accuracy_checkpoint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>swin_t</td>
      <td>32214868</td>
      <td>6891.976628</td>
      <td>1.980072</td>
      <td>5</td>
      <td>0.84085</td>
      <td>5</td>
      <td>/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_...</td>
      <td>/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_...</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-4951c842-0bff-4e68-acc5-716a31e903d9')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-4951c842-0bff-4e68-acc5-716a31e903d9 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-4951c842-0bff-4e68-acc5-716a31e903d9');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>



  <div id="df-5e6a0429-4f4f-4875-8095-4c80a06d95d2" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>epoch</th>
      <th>train_loss</th>
      <th>train_top1</th>
      <th>val_loss</th>
      <th>val_top1</th>
      <th>val_top5</th>
      <th>val_macro_precision</th>
      <th>val_macro_recall</th>
      <th>val_macro_f1</th>
      <th>generalization_gap</th>
      <th>learning_rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3.344596</td>
      <td>0.597623</td>
      <td>2.664705</td>
      <td>0.703798</td>
      <td>0.835216</td>
      <td>0.104985</td>
      <td>0.133549</td>
      <td>0.109191</td>
      <td>-0.106175</td>
      <td>0.000300</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>2.615776</td>
      <td>0.703325</td>
      <td>2.416874</td>
      <td>0.745045</td>
      <td>0.871296</td>
      <td>0.195054</td>
      <td>0.236752</td>
      <td>0.202803</td>
      <td>-0.041720</td>
      <td>0.000271</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>2.243540</td>
      <td>0.771895</td>
      <td>2.216636</td>
      <td>0.787781</td>
      <td>0.903056</td>
      <td>0.287714</td>
      <td>0.342193</td>
      <td>0.300928</td>
      <td>-0.015886</td>
      <td>0.000196</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>1.946612</td>
      <td>0.837168</td>
      <td>2.066445</td>
      <td>0.821788</td>
      <td>0.923023</td>
      <td>0.390747</td>
      <td>0.452830</td>
      <td>0.408020</td>
      <td>0.015380</td>
      <td>0.000104</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>1.746444</td>
      <td>0.885024</td>
      <td>1.980072</td>
      <td>0.840850</td>
      <td>0.932510</td>
      <td>0.445499</td>
      <td>0.502665</td>
      <td>0.462549</td>
      <td>0.044174</td>
      <td>0.000029</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-5e6a0429-4f4f-4875-8095-4c80a06d95d2')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-5e6a0429-4f4f-4875-8095-4c80a06d95d2 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-5e6a0429-4f4f-4875-8095-4c80a06d95d2');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>


# Swin Transformer Tiny Plots

```python
plot_training_history(
    swin_t_history,
    "Swin Transformer Tiny",
)
```

![Notebook output](README_assets/cell_027_output_00.png)

![Notebook output](README_assets/cell_027_output_01.png)

![Notebook output](README_assets/cell_027_output_02.png)

# Final Test Evaluation

```python
resnet50_test = evaluate_test_checkpoint("resnet50")
swin_t_test = evaluate_test_checkpoint("swin_t")

comparison = pd.DataFrame(
    [
        {
            "model": "ResNet-50",
            "parameters": resnet50_test["parameters"],
            "best_val_loss_epoch": resnet50_training_result["best_val_loss_epoch"],
            "best_val_accuracy_epoch": resnet50_training_result["best_val_accuracy_epoch"],
            "best_val_loss": resnet50_training_result["best_val_loss"],
            "best_val_accuracy": resnet50_training_result["best_val_accuracy"],
            "test_loss": resnet50_test["loss"],
            "test_top1": resnet50_test["top1"],
            "test_top5": resnet50_test["top5"],
            "test_macro_precision": resnet50_test["macro_precision"],
            "test_macro_recall": resnet50_test["macro_recall"],
            "test_macro_f1": resnet50_test["macro_f1"],
        },
        {
            "model": "Swin-T",
            "parameters": swin_t_test["parameters"],
            "best_val_loss_epoch": swin_t_training_result["best_val_loss_epoch"],
            "best_val_accuracy_epoch": swin_t_training_result["best_val_accuracy_epoch"],
            "best_val_loss": swin_t_training_result["best_val_loss"],
            "best_val_accuracy": swin_t_training_result["best_val_accuracy"],
            "test_loss": swin_t_test["loss"],
            "test_top1": swin_t_test["top1"],
            "test_top5": swin_t_test["top5"],
            "test_macro_precision": swin_t_test["macro_precision"],
            "test_macro_recall": swin_t_test["macro_recall"],
            "test_macro_f1": swin_t_test["macro_f1"],
        },
    ]
)

display(comparison)
```


  <div id="df-de3f01d7-bf24-4c84-8d97-6a312bc5a999" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>parameters</th>
      <th>best_val_loss_epoch</th>
      <th>best_val_accuracy_epoch</th>
      <th>best_val_loss</th>
      <th>best_val_accuracy</th>
      <th>test_loss</th>
      <th>test_top1</th>
      <th>test_top5</th>
      <th>test_macro_precision</th>
      <th>test_macro_recall</th>
      <th>test_macro_f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>ResNet-50</td>
      <td>36019226</td>
      <td>5</td>
      <td>5</td>
      <td>2.013523</td>
      <td>0.833436</td>
      <td>2.023353</td>
      <td>0.827999</td>
      <td>0.926837</td>
      <td>0.419984</td>
      <td>0.465358</td>
      <td>0.431272</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Swin-T</td>
      <td>32214868</td>
      <td>5</td>
      <td>5</td>
      <td>1.980072</td>
      <td>0.840850</td>
      <td>1.981490</td>
      <td>0.840126</td>
      <td>0.933824</td>
      <td>0.460632</td>
      <td>0.508937</td>
      <td>0.473054</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-de3f01d7-bf24-4c84-8d97-6a312bc5a999')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-de3f01d7-bf24-4c84-8d97-6a312bc5a999 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-de3f01d7-bf24-4c84-8d97-6a312bc5a999');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


  <div id="id_4ed86425-55df-45fe-b29d-c28bc9f03c77">
    <style>
      .colab-df-generate {
        background-color: #E8F0FE;
        border: none;
        border-radius: 50%;
        cursor: pointer;
        display: none;
        fill: #1967D2;
        height: 32px;
        padding: 0 0 0 0;
        width: 32px;
      }

      .colab-df-generate:hover {
        background-color: #E2EBFA;
        box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
        fill: #174EA6;
      }

      [theme=dark] .colab-df-generate {
        background-color: #3B4455;
        fill: #D2E3FC;
      }

      [theme=dark] .colab-df-generate:hover {
        background-color: #434B5C;
        box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
        filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
        fill: #FFFFFF;
      }
    </style>
    <button class="colab-df-generate" onclick="generateWithVariable('comparison')"
            title="Generate code using this dataframe."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px"viewBox="0 0 24 24"
       width="24px">
    <path d="M7,19H8.4L18.45,9,17,7.55,7,17.6ZM5,21V16.75L18.45,3.32a2,2,0,0,1,2.83,0l1.4,1.43a1.91,1.91,0,0,1,.58,1.4,1.91,1.91,0,0,1-.58,1.4L9.25,21ZM18.45,9,17,7.55Zm-12,3A5.31,5.31,0,0,0,4.9,8.1,5.31,5.31,0,0,0,1,6.5,5.31,5.31,0,0,0,4.9,4.9,5.31,5.31,0,0,0,6.5,1,5.31,5.31,0,0,0,8.1,4.9,5.31,5.31,0,0,0,12,6.5,5.46,5.46,0,0,0,6.5,12Z"/>
  </svg>
    </button>
    <script>
      (() => {
      const buttonEl =
        document.querySelector('#id_4ed86425-55df-45fe-b29d-c28bc9f03c77 button.colab-df-generate');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      buttonEl.onclick = () => {
        google.colab.notebook.generateWithVariable('comparison');
      }
      })();
    </script>
  </div>

    </div>
  </div>


# Model Comparison Plots

```python
plot_model_comparison(comparison)
```

![Notebook output](README_assets/cell_031_output_00.png)

# Edge Export

```python
resnet50_onnx = export_onnx_model("resnet50")
swin_t_onnx = export_onnx_model("swin_t")

labels_path = EXPORT_ROOT / "labels.json"
labels_path.write_text(
    json.dumps(
        {
            "class_to_idx": class_to_idx,
            "idx_to_class": {
                str(index): species
                for index, species in idx_to_class.items()
            },
            "image_size": IMAGE_SIZE,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        indent=2,
    ),
    encoding="utf-8",
)

comparison_path = EXPORT_ROOT / "model_comparison.csv"
comparison.to_csv(comparison_path, index=False)

print("ResNet-50 ONNX:", resnet50_onnx)
print("Swin-T ONNX:", swin_t_onnx)
print("Labels:", labels_path)
print("Comparison:", comparison_path)
```

```text
---------------------------------------------------------------------------
NameError                                 Traceback (most recent call last)
/tmp/ipykernel_12625/4068442500.py in <cell line: 0>()
----> 1 resnet50_onnx = export_onnx_model("resnet50")
      2 swin_t_onnx = export_onnx_model("swin_t")
      3
      4 labels_path = EXPORT_ROOT / "labels.json"
      5 labels_path.write_text(

NameError: name 'export_onnx_model' is not defined
```

# ONNX Verification

```python
import onnx
import onnxruntime as ort

def verify_onnx(path):
    model = onnx.load(path)
    onnx.checker.check_model(model)

    session = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )

    sample = np.random.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
    ).astype(np.float32)

    output = session.run(
        None,
        {"images": sample},
    )[0]

    return output.shape

print("ResNet-50:", verify_onnx(resnet50_onnx))
print("Swin-T:", verify_onnx(swin_t_onnx))
```

```text
ResNet-50: (1, 6106)
Swin-T: (1, 6106)
```

# Final Comparison and Conclusion

```python
best_top1 = comparison.loc[
    comparison["test_top1"].idxmax()
]

best_top5 = comparison.loc[
    comparison["test_top5"].idxmax()
]

best_f1 = comparison.loc[
    comparison["test_macro_f1"].idxmax()
]

print("Best Test Top-1:", best_top1["model"], f"{best_top1['test_top1']:.4f}")
print("Best Test Top-5:", best_top5["model"], f"{best_top5['test_top5']:.4f}")
print("Best Macro F1:", best_f1["model"], f"{best_f1['test_macro_f1']:.4f}")
print()
print("Edge deployment files:")
print(EXPORT_ROOT)
```

```text
Best Test Top-1: Swin-T 0.8401
Best Test Top-5: Swin-T 0.9338
Best Macro F1: Swin-T 0.4731

Edge deployment files:
/content/drive/MyDrive/ECGR4106/LaSBiRD_Final_Project/edge_export
```
