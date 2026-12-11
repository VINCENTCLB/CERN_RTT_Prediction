
from functools import partial

from architecture.blocks import NetFlowTPredictor, FlowVisionTransformer
import torch
import torch.nn as nn

# FLow Transformer congiguration


# dimensions of the input token embeddings 
FTRANSFORMER_EMBED_DIM = {'tiny': 96, 
                              'small': 192, 
                              'base': 768,
                              'large': 1024
                              }

#number of attention heads in the transformer blocks
FTRANSFORMER_ATTN_HEADS = {'tiny': 12, 
                              'small': 12, 
                              'base': 12,
                              'large': 16
                        }



def netflow_predictor(seed: int | None = None, **kwargs):
    model = NetFlowTPredictor(mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), seed=seed, **kwargs)
    return model

def ftransformer_tiny(cat_cardinalities: list[int], num_continuous: int, seed: int | None = None, **kwargs):
    model = FlowVisionTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        embed_dim=FTRANSFORMER_EMBED_DIM['tiny'],
        num_heads=FTRANSFORMER_ATTN_HEADS['tiny'],
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        seed=seed,
        **kwargs
    )
    return model

def ftransformer_small(cat_cardinalities: list[int], num_continuous: int, seed: int | None = None, **kwargs):
    model = FlowVisionTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        embed_dim=FTRANSFORMER_EMBED_DIM['small'],
        num_heads=FTRANSFORMER_ATTN_HEADS['small'],
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        seed=seed,
        **kwargs
    )
    return model

def ftransformer_base(cat_cardinalities: list[int], num_continuous: int, seed: int | None = None, **kwargs):
    model = FlowVisionTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        embed_dim=FTRANSFORMER_EMBED_DIM['base'],
        num_heads=FTRANSFORMER_ATTN_HEADS['base'],
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        seed=seed,
        **kwargs
    )
    return model

def ftransformer_large(cat_cardinalities: list[int], num_continuous: int, seed: int | None = None, **kwargs):
    model = FlowVisionTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        embed_dim=FTRANSFORMER_EMBED_DIM['large'],
        num_heads=FTRANSFORMER_ATTN_HEADS['large'],
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        seed=seed,
        **kwargs
    )
    return model