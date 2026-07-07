"""Small from-scratch Transformer encoder for authorship classification.

Embedding -> sinusoidal positional encoding -> N encoder layers -> mean-pool
over non-pad positions -> linear classifier. Sized to make good use of the
project's ROCm GPU (see authorship.train.device) while still training a
full 15-author run in minutes.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class AuthorshipTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 384,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        padding_mask = input_ids == self.pad_id  # (B, T), True where padded
        x = self.embedding(input_ids)
        x = self.pos_encoding(x)
        x = self.encoder(x, src_key_padding_mask=padding_mask)

        keep_mask = (~padding_mask).unsqueeze(-1).float()
        summed = (x * keep_mask).sum(dim=1)
        counts = keep_mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts

        return self.classifier(self.dropout(pooled))
