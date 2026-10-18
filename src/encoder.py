"""Bi-encoder with LoRA adapters: mean-pooled, L2-normalised text embeddings."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer


class LoraEncoder(torch.nn.Module):
    def __init__(self, model_name: str, lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.1, target_modules: list[str] | None = None,
                 use_lora: bool = True, max_length: int = 256):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        base = AutoModel.from_pretrained(model_name)
        if use_lora:
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=target_modules or ["query", "value"],
                             bias="none")
            base = get_peft_model(base, cfg)
        self.model = base
        self.max_length = max_length

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(texts, padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
        out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return F.normalize(pooled, dim=-1)

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        self.eval()
        chunks = [self(texts[i:i + batch_size]).cpu() for i in range(0, len(texts), batch_size)]
        return torch.cat(chunks) if chunks else torch.empty(0)

    def trainable_parameters(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return trainable, total


def in_batch_contrastive_loss(q: torch.Tensor, d: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """InfoNCE with in-batch negatives (symmetric)."""
    logits = q @ d.T / temperature
    labels = torch.arange(q.size(0), device=q.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
