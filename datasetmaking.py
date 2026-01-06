# ============================================
# FULL JSON TO LoRA-DATASET CONVERTER
# ============================================

# ============================================
# STEP 1: Imports
# ============================================
import requests
import json
import os
import random
from pathlib import Path

# ============================================
# STEP 2: Config
# ============================================
# URL of the JSON file
JSON_URL = "https://raw.githubusercontent.com/prantokhaan/math_translator/refs/heads/main/train.json"

# Output directory where Kaggle / IndicTrans expects the folder structure
OUTPUT_DIR = "/kaggle/working/bn-en-exp"

# Source and target languages
SRC_LANG_CODE = "ben_Beng"
TGT_LANG_CODE = "eng_Latn"

# Split ratio for train/dev
TRAIN_RATIO = 0.9
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ============================================
# STEP 3: Download JSON
# ============================================
print(" | > Downloading JSON dataset ...")
response = requests.get(JSON_URL)
response.raise_for_status()
data = response.json()
print(f" | > Total raw samples: {len(data)}")

# ============================================
# STEP 4: Clean & Validate
# ============================================
cleaned = []

for i, item in enumerate(data):
    bn = item.get("bn", "").strip()
    en = item.get("en", "").strip()

    # Skip broken / empty samples
    if not bn or not en:
        continue

    cleaned.append((bn, en))

print(f" | > Valid samples after cleaning: {len(cleaned)}")

# ============================================
# STEP 5: Shuffle & Split
# ============================================
random.shuffle(cleaned)
split_idx = int(len(cleaned) * TRAIN_RATIO)
train_data = cleaned[:split_idx]
dev_data = cleaned[split_idx:]

print(f" | > Train samples: {len(train_data)}")
print(f" | > Dev samples: {len(dev_data)}")

# ============================================
# STEP 6: Create Folder Structure
# ============================================
def make_dirs(split):
    base = Path(OUTPUT_DIR) / split / f"{SRC_LANG_CODE}-{TGT_LANG_CODE}"
    base.mkdir(parents=True, exist_ok=True)
    return base

train_dir = make_dirs("train")
dev_dir = make_dirs("dev")

# ============================================
# STEP 7: Write Parallel Files
# ============================================
def write_parallel(data, out_dir, split_name):
    src_path = out_dir / f"{split_name}.{SRC_LANG_CODE}"
    tgt_path = out_dir / f"{split_name}.{TGT_LANG_CODE}"

    with open(src_path, "w", encoding="utf-8") as src_f, \
         open(tgt_path, "w", encoding="utf-8") as tgt_f:
        for src_text, tgt_text in data:
            src_f.write(src_text.replace("\n", " ") + "\n")
            tgt_f.write(tgt_text.replace("\n", " ") + "\n")

write_parallel(train_data, train_dir, "train")
write_parallel(dev_data, dev_dir, "dev")

# ============================================
# STEP 8: Sanity Check
# ============================================
print("\n | > Sample check:")
with open(train_dir / f"train.{SRC_LANG_CODE}", encoding="utf-8") as f:
    print(" | > SRC:", f.readline().strip())

with open(train_dir / f"train.{TGT_LANG_CODE}", encoding="utf-8") as f:
    print(" | > TGT:", f.readline().strip())

print("\n✅ Dataset conversion complete!")
print(f"📂 Output directory: {OUTPUT_DIR}")
