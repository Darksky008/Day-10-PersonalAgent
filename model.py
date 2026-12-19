from pathlib import Path
import torch
import torch.nn as nn


class CausalSLM(nn.Module):
    """PyTorch-based character-level causal Transformer Small Language Model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.dropout = dropout

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=n_embd * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.output = nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds context window ({self.block_size})."
            )

        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        # Upper-triangular boolean mask prevents attending to future positions.
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=idx.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.transformer(x, mask=causal_mask)
        return self.output(x)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 20,
    ) -> torch.Tensor:
        """Autoregressively sample new token IDs using temperature and top-k sampling."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits = self(idx_cond)[:, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    top_values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < top_values[:, [-1]], float("-inf"))

                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)
        return idx


def encode_text(text: str, stoi: dict[str, int]) -> tuple[list[int], list[str]]:
    """Encode text to token IDs, skipping and reporting unsupported characters."""
    token_ids: list[int] = []
    unsupported: list[str] = []
    for ch in text:
        if ch in stoi:
            token_ids.append(stoi[ch])
        elif ch not in unsupported:
            unsupported.append(ch)
    return token_ids, unsupported


def decode_tokens(token_ids: list[int], itos: dict[int, str]) -> str:
    """Decode token IDs back into a string."""
    return "".join(itos.get(int(idx), "") for idx in token_ids)


def load_model(
    checkpoint_path: str | Path = "personal_slm_final.pt",
    device: str | torch.device = "cpu",
) -> tuple[CausalSLM, dict[str, int], dict[int, str], dict]:
    """Load the trained checkpoint and reconstruct the CausalSLM model on CPU."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path.resolve()}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]

    model = CausalSLM(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, stoi, itos, config
