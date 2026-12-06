import math
import torch
import torch.nn as nn


class NumericalFeatureTokenizer(nn.Module):
    """Biến đổi từng đặc trưng số x_j thành vector d_model: Token_j = b_j + x_j * W_j"""
    def __init__(self, n_num_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, n_num_features, d_model))
        self.bias = nn.Parameter(torch.empty(1, n_num_features, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (B, n_num) -> (B, n_num, 1) -> (B, n_num, d_model)
        return x_num.unsqueeze(-1) * self.weight + self.bias


class CategoricalFeatureTokenizer(nn.Module):
    """Ánh xạ từng đặc trưng phân loại qua bảng Embedding riêng biệt"""
    def __init__(self, cardinalities: list[int], d_model: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=card, embedding_dim=d_model)
            for card in cardinalities
        ])

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        # x_cat: (B, n_cat) -> (B, n_cat, d_model)
        tokens = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.stack(tokens, dim=1)


class TransformerEncoderBlock(nn.Module):
    """Khối Pre-Norm Transformer Encoder hỗ trợ trích xuất Attention Weights"""
    def __init__(self, d_model: int, n_heads: int, d_ffn: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor):
        # Self-Attention với Pre-LayerNorm
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(x_norm, x_norm, x_norm, need_weights=True)
        x = x + self.dropout1(attn_out)

        # Feed-Forward Network
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class FTTransformer(nn.Module):
    """Kiến trúc đầy đủ Feature Tokenizer + Transformer cho dữ liệu dạng bảng"""
    def __init__(self, n_num_features: int, cat_cardinalities: list[int],
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 3,
                 d_ffn: int = 128, dropout: float = 0.2):
        super().__init__()
        self.num_tokenizer = NumericalFeatureTokenizer(n_num_features, d_model)
        self.cat_tokenizer = CategoricalFeatureTokenizer(cat_cardinalities, d_model)

        # Token tổng hợp [CLS] đứng đầu chuỗi đặc trưng
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ffn, dropout)
            for _ in range(n_layers)
        ])

        # Khối dự đoán đầu ra từ vector biểu diễn của [CLS]
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, return_attn: bool = False):
        batch_size = x_num.size(0)
        num_tokens = self.num_tokenizer(x_num)                  # (B, n_num, d)
        cat_tokens = self.cat_tokenizer(x_cat)                  # (B, n_cat, d)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 1, d)

        # Ghép thành chuỗi 18 token: [CLS] + 10 đặc trưng số + 7 đặc trưng phân loại
        x = torch.cat([cls_tokens, num_tokens, cat_tokens], dim=1)

        all_attns = []
        for layer in self.layers:
            x, attn_w = layer(x)
            all_attns.append(attn_w)

        # Lấy đầu ra tại vị trí token [CLS] (index 0) để phân loại
        cls_output = x[:, 0, :]
        logits = self.head(cls_output).squeeze(-1)

        if return_attn:
            return logits, all_attns
        return logits