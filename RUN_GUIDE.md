# DLFA Python-Only Run Guide

This project now runs fully with `.py` scripts (no notebook required).

## 1. Project Scripts

- `split_data.py`: Split source train data into `dataset/train`, `dataset/val`, `dataset/test` and save split summary.
- `eda.py`: Dataset distribution analysis and EDA plots/reports.
- `preprocess_data.py`: Build train/validation generators and save preprocessing metadata.
- `model_def.py`: CNN architecture definition.
- `train_model.py`: Train CNN with EarlyStopping and save model + training plots.
- `evaluate_model.py`: Evaluate model on test set, classification report, confusion matrix.
- `realtime_driver_state.py`: Webcam-based real-time detection with drowsy alert.

## 2. Expected Dataset Structure

Use either `dataset` or `Dataset` root:

```text
dataset/
  train/
    open/ or Open/
    closed/ or Closed/
    yawn/
    no_yawn/
  val/
    ...same classes...
  test/
    ...same classes...
```

If you only have one source train folder, run `split_data.py` first.

## 3. Environment Setup

### Windows PowerShell

```powershell
cd C:\Users\kosada bhat\Desktop\DLFA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run Pipeline Step by Step

### Step 1: (Optional) Create train/val/test split

```powershell
python split_data.py --source-train Dataset\train --output-root dataset
```

Notes:
- Use `--source-train` only if needed.
- Output split folders are written under `dataset/` by default.

### Step 2: Run EDA and save reports

```powershell
python eda.py
```

### Step 3: Verify preprocessing setup

```powershell
python preprocess_data.py
```

### Step 4: Train model

```powershell
python train_model.py
```

### Step 5: Evaluate model on test set

```powershell
python evaluate_model.py
```

### Step 6: Real-time webcam detection

```powershell
python realtime_driver_state.py
```

Optional tuning:

```powershell
python realtime_driver_state.py --alert-frames 15 --smooth-window 9
```

## 5. Where All Outputs Are Stored

All persistent outputs are saved under `outputs/`:

```text
outputs/
  split/
    split_summary.csv
    split_summary.txt
  eda/
    class_distribution.csv
    class_distribution.txt
    class_distribution.png
  preprocess/
    preprocess_metadata.json
  models/
    drowsiness_model.h5
  training/
    history.csv
    accuracy.png
    loss.png
  evaluation/
    test_metrics.txt
    classification_report.txt
    confusion_matrix.png
```

## 6. Quick Health Checks

If something fails:

1. Confirm active environment:
   ```powershell
   where python
   python --version
   ```
2. Reinstall dependencies:
   ```powershell
   pip install -r requirements.txt --upgrade
   ```
3. Confirm model exists before evaluation/realtime:
   - `outputs/models/drowsiness_model.h5`
4. Confirm test folder exists before evaluation:
   - `dataset/test` or `Dataset/test`

## 7. Recommended Execution Order

1. `split_data.py` (only if split not ready)
2. `eda.py`
3. `preprocess_data.py`
4. `train_model.py`
5. `evaluate_model.py`
6. `realtime_driver_state.py`
