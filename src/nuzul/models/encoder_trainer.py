"""PyTorch / HuggingFace fine-tuning and ONNX CPU export for CAMeLBERT-Mix and MARBERTv2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from nuzul.data.cleaning import clean_review_text
from nuzul.models.calibration import TemperatureScaler


def train_arabic_encoder(
    model_hub_id: str,
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    category_slugs: list[str],
    output_dir: Path,
    max_length: int = 192,
    batch_size: int = 32,
    learning_rate: float = 3e-5,
    epochs: int = 5,
    fp16: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune an Arabic BERT encoder on an 8GB GPU (e.g., RTX 5070 Laptop) + calibrate."""
    import torch
    from sklearn.metrics import f1_score
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)

    class _ReviewDataset(Dataset):  # type: ignore[misc]
        def __init__(self, texts: list[str], labels: np.ndarray) -> None:
            cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
            self.enc = tokenizer(
                cleaned,
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )
            self.labels = labels.astype(np.float32)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    train_ds = _ReviewDataset(train_texts, y_train)
    val_ds = _ReviewDataset(val_texts, y_val)

    id2label = {i: slug for i, slug in enumerate(category_slugs)}
    label2id = {slug: i for i, slug in enumerate(category_slugs)}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_hub_id,
        num_labels=len(category_slugs),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )

    # Positive class weighting for rare operational classes
    pos_counts = np.maximum(y_train.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(y_train) - pos_counts, 1.0)
    pos_weight = torch.tensor(np.clip(neg_counts / pos_counts, 1.0, 8.0), dtype=torch.float32)

    class _WeightedMultilabelTrainer(Trainer):  # type: ignore[misc]
        def compute_loss(
            self,
            model_obj: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            labels = inputs.pop("labels")
            outputs = model_obj(**inputs)
            logits = outputs.logits
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= 0.5).astype(int)
        return {
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    use_fp16 = bool(fp16 and torch.cuda.is_available())

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=0.1,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=20,
        seed=seed,
        report_to="none",
    )

    trainer = _WeightedMultilabelTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0

    val_out = trainer.predict(val_ds)
    scaler = TemperatureScaler().fit_from_logits(val_out.predictions, y_val)

    best_dir = output_dir / "best_model"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    temps_list = (
        scaler.temperatures_.tolist()
        if scaler.temperatures_ is not None
        else [1.0] * len(category_slugs)
    )
    (best_dir / "temperature_scaling.json").write_text(
        json.dumps({"category_slugs": category_slugs, "temperatures": temps_list}, indent=2),
        encoding="utf-8",
    )

    return {
        "model_hub_id": model_hub_id,
        "seed": seed,
        "train_seconds": train_seconds,
        "temperatures": temps_list,
        "best_dir": str(best_dir),
    }


def export_encoder_to_onnx(
    checkpoint_dir: Path, onnx_output_path: Path, max_length: int = 192
) -> Path:
    """Export fine-tuned CAMeLBERT-Mix checkpoint to ONNX for free Hugging Face Spaces CPU hosting."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    model.eval()

    dummy = tokenizer(
        ["المكيف معطل والغرفة تحتاج تنظيف"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )
    return onnx_output_path


class OnnxArabicRouter:
    """Sub-40ms CPU inference wrapper using ONNX Runtime + saved Temperature Scaling."""

    def __init__(self, checkpoint_dir: Path, onnx_path: Path, max_length: int = 192) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
        self.session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        cal = json.loads((checkpoint_dir / "temperature_scaling.json").read_text(encoding="utf-8"))
        self.category_slugs: list[str] = list(cal["category_slugs"])
        self.temperatures = np.asarray(cal["temperatures"], dtype=np.float64)
        self.max_length = max_length

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        from scipy.special import expit

        cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
        enc = self.tokenizer(
            cleaned,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        all_logits: list[np.ndarray] = []
        for idx in range(len(cleaned)):
            row_logits = self.session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"][idx : idx + 1].astype(np.int64),
                    "attention_mask": enc["attention_mask"][idx : idx + 1].astype(np.int64),
                },
            )[0]
            all_logits.append(row_logits[0])
        logits = np.asarray(all_logits, dtype=np.float64)
        return np.clip(expit(logits / self.temperatures[None, :]), 0.01, 0.99)


class TorchArabicRouter:
    """Direct PyTorch inference wrapper for fine-tuned CAMeLBERT-Mix + Temperature Scaling."""

    def __init__(self, checkpoint_dir: Path, max_length: int = 192) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir)).to(
            self.device
        )
        self.model.eval()
        cal = json.loads((checkpoint_dir / "temperature_scaling.json").read_text(encoding="utf-8"))
        self.category_slugs: list[str] = list(cal["category_slugs"])
        self.temperatures = np.asarray(cal["temperatures"], dtype=np.float64)
        self.max_length = max_length

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        import torch
        from scipy.special import expit

        cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits.detach().cpu().numpy()
        return np.clip(expit(logits / self.temperatures[None, :]), 0.01, 0.99)
