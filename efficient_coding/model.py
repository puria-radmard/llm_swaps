import torch
from torch import nn
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class ModelOutput:
    """Container for model outputs and intermediates."""
    output: torch.Tensor  # [b, s, 2] - predicted next stimulus
    embeddings: List[torch.Tensor]  # [layer tensors of shape [b, s, d]]
    attn_weights: List[torch.Tensor]  # [layer tensors of shape [b, 1, s, s]]
    mlp_hiddens: List[torch.Tensor]  # [layer tensors of shape [b, s, mlp_dim]]


class TransformerBlock(nn.Module):
    """Single transformer block with attention + MLP + residual connections."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Pre-attention layer norm
        self.ln1 = nn.LayerNorm(embed_dim)
        
        # Attention projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        
        # Pre-MLP layer norm
        self.ln2 = nn.LayerNorm(embed_dim)
        
        # MLP
        mlp_dim = embed_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def attention(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Compute scaled dot-product attention.
        
        Args:
            x: [b, s, d]
            mask: [s, s] causal mask
            
        Returns:
            output: [b, s, d]
            attn_weights: [b, num_heads, s, s]
        """
        b, s, d = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)  # [b, nh, s, hd]
        k = self.k_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scale = 1.0 / (self.head_dim ** 0.5)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [b, nh, s, s]
        
        # Apply causal mask
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # [b, nh, s, hd]
        out = out.transpose(1, 2).contiguous().view(b, s, d)  # [b, s, d]
        out = self.out_proj(out)
        
        return out, attn_weights
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: [b, s, d]
            mask: [s, s] causal mask
            
        Returns:
            output: [b, s, d]
            attn_weights: [b, num_heads, s, s]
        """
        # Attention with residual
        attn_out, attn_weights = self.attention(self.ln1(x), mask)
        x = x + attn_out
        
        # MLP with residual
        mlp_fan_out = self.mlp[0](self.ln2(x))
        mlp_out = self.mlp[1:](mlp_fan_out)
        x = x + mlp_out
        
        return x, attn_weights, mlp_fan_out


class ContinuousTransformer(nn.Module):
    """
    Transformer for continuous 2D input/output sequences.
    
    Args:
        input_dim: dimension of input stimuli (2 for unit circle)
        embed_dim: hidden dimension of transformer
        num_layers: number of transformer blocks
        num_heads: number of attention heads per block
        max_seq_len: maximum sequence length for positional embeddings
        mlp_ratio: expansion ratio for MLP hidden dimension
        dropout: dropout probability
    """
    
    def __init__(
        self,
        input_dim: int = 2,
        embed_dim: int = 64,
        num_layers: int = 4,
        num_heads: int = 1,
        max_seq_len: int = 200,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, embed_dim)
        
        # Learned positional embeddings
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim, input_dim)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, x: torch.Tensor, return_intermediates: bool = True, retain_gradients: bool = False):
        """
        Forward pass.
        
        Args:
            x: [b, s, 2] input stimuli
            return_intermediates: whether to return intermediate activations
            retain_gradients: if True, don't detach embeddings (for gradient computation)
            
        Returns:
            ModelOutput with:
                - output: [b, s, 2] predicted next stimuli
                - embeddings: list of [b, s, d] tensors (one per layer, plus input)
                - attn_weights: list of [b, num_heads, s, s] tensors
        """
        b, s, _ = x.shape
        
        # Create causal mask [s, s]
        causal_mask = torch.tril(torch.ones(s, s, device=x.device))
        
        # Input projection + positional embeddings
        x = self.input_proj(x)  # [b, s, d]
        pos_ids = torch.arange(s, device=x.device).unsqueeze(0).expand(b, -1)  # [b, s]
        x = x + self.pos_emb(pos_ids)
        
        # Store intermediates
        if return_intermediates:
            embeddings = [x.clone() if retain_gradients else x.detach().clone()]
        else:
            embeddings = []
        attn_weights = []
        mlp_hiddens = []
        
        # Apply transformer blocks
        for block in self.blocks:
            x, attn_w, mlp_hidden = block(x, mask=causal_mask)
            
            if return_intermediates:
                embeddings.append(x.clone() if retain_gradients else x.detach().clone())
                attn_weights.append(attn_w.clone() if retain_gradients else attn_w.detach().clone())
                mlp_hiddens.append(mlp_hidden.clone() if retain_gradients else x.detach().clone())
        
        # Output projection
        output = self.output_proj(x)  # [b, s, 2]
        
        return ModelOutput(
            output=output,
            embeddings=embeddings,
            attn_weights=attn_weights,
            mlp_hiddens=mlp_hiddens
        )


# Example usage
if __name__ == "__main__":
    # Create model
    model = ContinuousTransformer(
        input_dim=2,
        embed_dim=64,
        num_layers=4,
        num_heads=1,
        max_seq_len=200,
        mlp_ratio=2,
        dropout=0.1
    )
    
    # Test forward pass
    batch_size = 8
    seq_len = 50
    x = torch.randn(batch_size, seq_len, 2)
    
    output = model(x)
    
    print("Model output shapes:")
    print(f"Output: {output.output.shape}")  # [8, 50, 2]
    print(f"Number of embedding layers: {len(output.embeddings)}")  # 5 (input + 4 blocks)
    print(f"Number of attention weight tensors: {len(output.attn_weights)}")  # 4
    if output.embeddings:
        print(f"Embedding shape: {output.embeddings[0].shape}")  # [8, 50, 64]
    if output.attn_weights:
        print(f"Attention weights shape: {output.attn_weights[0].shape}")  # [8, 1, 50, 50]
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")