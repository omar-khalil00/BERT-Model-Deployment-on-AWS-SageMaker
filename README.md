# DistilBERT Email Routing: Fine-tuning and AWS SageMaker Deployment

Fine-tunes DistilBERT to route customer-support emails to one of five departments, then deploys the model as a real-time AWS SageMaker endpoint with a custom inference handler.

**Input:** email subject + body → **Output:** predicted department, confidence, and the full probability distribution.

## Results

| Metric | Value |
|---|---|
| Test accuracy (held-out split) | **79.6%** |
| Majority-class baseline (always "Technical Support") | ≈ 49% (share of the train split) |
| Training time / peak GPU memory | see notebook output / 2.9 GB |
| Test inference (batch size 1, GPU, whole test set) | 9.9 s, 1.05 GB peak |


## Data

- Source: [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) on the Hugging Face Hub (check the dataset card for its licence before reusing).
- Filtering: English tickets only, and only the five target queues below.
- Split: shuffled 80 / 10 / 10 train / validation / test, `seed=42` (about 13.2k train and 1.7k each for validation and test).
- Model input: `"{subject} {body}"`, truncated to 512 tokens.

| Department (queue) | Train examples |
|---|---|
| Technical Support | 6,476 |
| Customer Service | 3,471 |
| Billing and Payments | 2,307 |
| Sales and Pre-Sales | 655 |
| General Inquiry | 340 |


## Model and training

- `distilbert-base-uncased` with a sequence-classification head (5 labels)
- AdamW, learning rate 5e-5, batch size 16, 4 epochs, dynamic padding
- Evaluated once on the test split; the validation split was not used for tuning


## Deployment on AWS SageMaker

1. Save the fine-tuned model, tokenizer and `label_mapping.json`.
2. Write `inference.py` with the four SageMaker handlers: `model_fn`, `input_fn`, `predict_fn`, `output_fn`.
3. Package everything as `model.tar.gz` (about 236 MB) and upload it to S3.
4. Create a SageMaker model using the Hugging Face PyTorch inference container (PyTorch 2.0.0, Transformers 4.28.1, CPU).
5. Create the endpoint config and a real-time endpoint on `ml.m5.xlarge` (region `eu-north-1`).
6. Invoke it with `sagemaker-runtime`.



Example request:

```json
{
  "subject": "Cannot login to account",
  "body": "I tried resetting my password but the email never arrived. Need urgent help!"
}
```

Example response:

```json
[
  {
    "predicted_queue": "Technical Support",
    "confidence": 0.993,
    "all_probabilities": {
      "Billing and Payments": 0.0004,
      "Customer Service": 0.0051,
      "General Inquiry": 0.0009,
      "Sales and Pre-Sales": 0.0004,
      "Technical Support": 0.9933
    }
  }
]
