# Cat vs Dog Classifier (PyTorch + FastAPI)

Simple demo app to show end-to-end PyTorch skills:
- dataset prep
- transfer learning training
- evaluation artifacts
- web interface for inference
- OpenAI image generation for demo inputs

This project trains a `resnet18` model to classify images as `cat` or `dog`, then serves predictions through a FastAPI web app.

## 1. Project Structure

```text
.
|- app/
|  |- infer.py
|  |- main.py
|  |- static/style.css
|  `- templates/index.html
|- training/
|  |- evaluate.py
|  `- train.py
|- prepare_data.py
|- requirements.txt
`- README.md
```

## 2. Dataset

Source: Microsoft Cats vs Dogs (`PetImages` folder with `Cat/` and `Dog/`).
Download link: https://www.microsoft.com/en-us/download/details.aspx?id=54765

`PetImages/` is intentionally not included in this repo. Download it yourself, then place it in the project root.

After download/unzip, place it in repo root:

```text
PetImages/
  Cat/
  Dog/
```

Then build train/val/test splits:

```powershell
python prepare_data.py --source-dir PetImages --output-dir data/split_v3 --seed 42
```

Default split ratios:
- train: 70%
- val: 15%
- test: 15%

## 3. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### PyTorch GPU Install (NVIDIA)

If `torch.cuda.is_available()` is `False`, install CUDA-enabled PyTorch wheels:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

CPU-only fallback:

```powershell
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Optional GPU check:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 4. Train

```powershell
python training/train.py --data-dir data/split_v3 --epochs 5 --batch-size 64 --freeze-backbone
```

Outputs:
- `models/best_model.pth`
- `outputs/history.json`
- `outputs/training_curves.png`

## 5. Evaluate

```powershell
python training/evaluate.py --data-dir data/split_v3 --model-path models/best_model.pth
```

Outputs:
- `outputs/metrics.json`
- `outputs/confusion_matrix.png`

## Results

Latest test metrics (`outputs/metrics.json`):
- Accuracy: **97.57%**
- Precision (dog): **97.45%**
- Recall (dog): **97.71%**
- F1 (dog): **97.58%**
- Test samples: **3752**

## 6. Run Web App

Set API key for OpenAI image generation:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

Start server:

```powershell
uvicorn app.main:app --reload
```

Open:
- http://127.0.0.1:8000

UI flow:
1. Upload your own image and click `Predict`.
2. Or click `Generate Cat/Dog Image (OpenAI)`.
3. Click `Classify Generated Image` to run PyTorch inference.

## 7. Demo

I have no cats or dogs, which is why I added the functionality to generate an image via the OpenAI API.

![Cat demo](demo/cat-demo.png)

![Dog demo](demo/dog-demo.png)


## 8. Notes

- If app startup shows model load error, train first so `models/best_model.pth` exists.
- If `OPENAI_API_KEY` is missing, generation button shows a clear error.
- Current `.gitignore` excludes large artifacts (`data/`, `models/`, `outputs/`) by default.
