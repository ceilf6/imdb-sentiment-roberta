# IMDB Sentiment RoBERTa

High-accuracy IMDB sentiment classification project for the 2026 machine learning course.

This project uses the domain-finetuned RoBERTa model `textattack/roberta-base-imdb`, evaluates it on the course `imdb_top_500.csv` dataset, and uploads a standard Hugging Face model snapshot plus metrics through GitHub Actions.

## Links

- GitHub: https://github.com/ceilf6/imdb-sentiment-roberta
- Hugging Face: https://huggingface.co/ceilf6/imdb-sentiment-roberta

## Quality Gate

The CI workflow fails unless evaluation accuracy is at least `0.92`.

Current verified result on `imdb_top_500.csv`:

- Accuracy: `0.984`
- Correct: `492 / 500`

## Local Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python predict.py "This movie is great and deeply moving."
```

`train.py` writes a complete Hugging Face-compatible model repo to `artifacts/`, including:

- `config.json`
- `model.safetensors`
- tokenizer files
- `metrics.json`
- `predictions.csv`
- `README.md`

## CI/CD

`.github/workflows/train-and-upload.yml` runs on pushes to `main` and manual dispatch. It evaluates the model, enforces the accuracy gate, and uploads `artifacts/` to Hugging Face using the `HF_TOKEN` repository secret.

