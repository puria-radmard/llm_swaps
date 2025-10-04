from dataclasses import dataclass
from typing import Optional, List
import torch
from torch import nn
from torchtune.modules import RotaryPositionalEmbeddings

from multiitem.attention import MultiHeadAttention, AttentionOutput


@dataclass
class ModelOutput:
    logits: torch.Tensor
    head_outputs: List[torch.Tensor]  # [layer tensors]
    attn_weights: List[torch.Tensor]  # [layer tensors]
    embeddings: List[torch.Tensor]  # [layer tensors]


class WorkingMemoryModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        output_size: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        max_seq_len: int
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.max_seq_len = max_seq_len
        
        self.tok_embeddings = nn.Embedding(vocab_size, embed_dim)
        
        rope = RotaryPositionalEmbeddings(dim=self.head_dim, max_seq_len=max_seq_len)
        
        layers = []
        for _ in range(num_layers):
            self_attn = MultiHeadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_kv_heads=num_heads,
                head_dim=self.head_dim,
                q_proj=nn.Linear(embed_dim, num_heads * self.head_dim, bias=False),
                k_proj=nn.Linear(embed_dim, num_heads * self.head_dim, bias=False),
                v_proj=nn.Linear(embed_dim, num_heads * self.head_dim, bias=False),
                output_proj=nn.Identity(),
                pos_embeddings=rope,
                max_seq_len=max_seq_len,
            )
            layers.append(self_attn)
        
        self.layers = nn.ModuleList(layers)
        self.output_proj = nn.Linear(embed_dim, output_size, bias=False)
    
    def forward(
        self, 
        x: torch.Tensor,
        layer_interventions: Optional[dict] = None,  # {layer_idx: {head_idx: tensor}}
    ):
        x = self.tok_embeddings(x)
        all_embeddings = [x.detach()]
        all_head_outputs = []
        all_attn_weights = []

        for layer_idx, layer in enumerate(self.layers):
            attn_out: AttentionOutput = layer(
                x, x,
                head_interventions=layer_interventions.get(layer_idx) if layer_interventions else None
            )
            
            all_head_outputs.append(attn_out.head_outputs.detach())
            all_attn_weights.append(attn_out.attn_weights.detach())
            all_embeddings.append(attn_out.output.detach())
            
            x = attn_out.output

        x = self.output_proj(x)

        return ModelOutput(
            logits=x,
            embeddings=all_embeddings,
            head_outputs=all_head_outputs,
            attn_weights=all_attn_weights
        )
