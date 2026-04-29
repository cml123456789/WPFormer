import torch
from torch import nn, Tensor
from typing import Optional
import torch.nn.functional as F
import numpy as np
import torch.fft
from layers.All_layers import *
from layers.attention import _MultiheadAttention

class MultiBandFilter(nn.Module):
    def __init__(self, n_bands=4, init_alpha=None):
        super().__init__()
        self.n_bands = n_bands
        # 每个频带一个可学习权重
        if init_alpha is None:
            init_alpha = torch.ones(n_bands) / n_bands
        self.alpha = nn.Parameter(init_alpha)

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape
        # FFT
        freq = torch.fft.rfft(x, dim=1)
        band_size = freq.size(1) // self.n_bands

        outputs = []
        for i in range(self.n_bands):
            f_band = torch.zeros_like(freq)
            start = i * band_size
            end = (i + 1) * band_size if i < self.n_bands - 1 else freq.size(1)
            f_band[:, start:end, :] = freq[:, start:end, :]
            x_band = torch.fft.irfft(f_band, n=L, dim=1)  # [B, L, D]
            outputs.append(x_band)

        # 融合
        stacked = torch.stack(outputs, dim=0)
        weights = torch.softmax(self.alpha, dim=0).view(self.n_bands, 1, 1, 1)
        fused = (weights * stacked).sum(dim=0)

        return fused




class TSTiEncoder(nn.Module):  
    def __init__(self, enc_in, patch_num, patch_len,
                 n_layers=3, d_model=128, n_heads=16, d_k=None, d_v=None,
                 d_ff=256, norm='BatchNorm', attn_dropout=0., dropout=0., act="gelu", store_attn=False,
                 key_padding_mask='auto', padding_var=None, attn_mask=None, res_attention=True, pre_norm=False,
                 pe='zeros', learn_pe=True, verbose=False, use_deformable=False, deform_config=None,**kwargs):
        super().__init__()

        self.patch_num = patch_num
        self.patch_len = patch_len

        q_len = patch_num
        self.W_P = nn.Linear(patch_len, d_model)

        self.seq_len = q_len

        # Positional encoding
        self.W_pos = positional_encoding(pe, learn_pe, q_len, d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)



        self.deform_config = deform_config or {}
        # Encoder
        self.encoder = TSTEncoder(q_len, d_model, n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm,
                                  attn_dropout=attn_dropout, dropout=dropout,
                                  pre_norm=pre_norm, activation=act, res_attention=res_attention, n_layers=n_layers,
                                  store_attn=store_attn, pos=self.W_pos,
                                  use_deformable=use_deformable,
                                  deform_config=self.deform_config,  # 传递配置
                                  enc_in=enc_in
                                  )

    def forward(self, x) -> Tensor: 
        n_vars = x.shape[1]

        # Input encoding
        x = x.permute(0, 1, 3, 2)  
        x = self.W_P(x)
        u = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))  

       
        W_pos = self.W_pos.to(u.device)

        
        if u.shape[1] != W_pos.shape[0]:
            W_pos = positional_encoding('zeros', True, u.shape[1], W_pos.shape[1]).to(u.device)

        u = self.dropout(u )


        # Encoder
        z = self.encoder(u)
        z = torch.reshape(z, (-1, n_vars, z.shape[-2], z.shape[-1]))

        z = z.permute(0, 1, 3, 2)  
        return z

    # Cell


class TSTEncoder(nn.Module):
    def __init__(self, q_len, d_model, n_heads, d_k=None, d_v=None, d_ff=None,
                 norm='BatchNorm', attn_dropout=0., dropout=0., activation='gelu',
                 res_attention=False, n_layers=1, pre_norm=False, store_attn=False,
                 pos=None,use_deformable=False, deform_config=None,enc_in=None,apply_every: int = 1
                 ):
        super().__init__()

        self.layers = nn.ModuleList(
            [TSTEncoderLayer(q_len, d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, norm=norm,
                             attn_dropout=attn_dropout, dropout=dropout,
                             activation=activation, res_attention=res_attention,
                             pre_norm=pre_norm, store_attn=store_attn, pos=pos,
                             use_deformable=use_deformable,
                             deform_config=deform_config,
                             enc_in=enc_in
                             ) for i in range(n_layers)])
        self.res_attention = res_attention
        self.enc_in=enc_in

    def forward(self, src: Tensor, key_padding_mask: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None):
        output = src
        scores = None

        for idx,mod in enumerate(self.layers):
            if self.res_attention:
                layer_output = mod(
                    output,
                    prev=scores,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask
                )

                if isinstance(layer_output, tuple):
                    output, scores = layer_output
                else:
                    output = layer_output
                    scores = None
            else:
                output = mod(
                    output,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask
                )
        return output



class TSTEncoderLayer(nn.Module):
    def __init__(self, q_len, d_model, n_heads, d_k=None, d_v=None, d_ff=256, store_attn=False,
                 norm='BatchNorm', attn_dropout=0, dropout=0., bias=True, activation="gelu", res_attention=False,
                 pre_norm=False, pos=None,use_deformable=True, deform_config=None,use_sci=True,enc_in=None,
                 use_freq_filter=True, cutoff=0.25):
        super().__init__()
        assert not d_model % n_heads, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        self.use_deformable = use_deformable
        self.d_model=d_model
        self.deform_config = deform_config or {}
        self.use_sci=use_sci
        # Multi-Head attention
        self.res_attention = res_attention
        self.self_attn = _MultiheadAttention(d_model, n_heads, d_k, d_v, attn_dropout=attn_dropout,
                                             proj_dropout=dropout, res_attention=res_attention, pos=pos,
                                             use_deformable=use_deformable,
                                             kernel_size=deform_config.get('kernel_size', 5) if deform_config else 5,
                                             n_groups=deform_config.get('n_groups', 4) if deform_config else 4,
                                             no_off=deform_config.get('no_off', False) if deform_config else False,
                                             rpb=deform_config.get('rpb', True) if deform_config else True,
                                             use_coint = True,  # 启用协整注意力
                                             coint_config = {'max_len': q_len}
                                             )


        # Add & Norm
        self.dropout_attn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        # Position-wise Feed-Forward
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff, bias=bias),
                                get_activation_fn(activation),
                                nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model, bias=bias))

        # Add & Norm
        self.dropout_ffn = nn.Dropout(dropout)
        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(d_model), Transpose(1, 2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)

        self.pre_norm = pre_norm
        self.store_attn = store_attn
        self.use_freq_filter = use_freq_filter
        if use_freq_filter:
            self.freq_filter = MultiBandFilter(n_bands=2)

    def forward(self, src: Tensor, prev: Optional[Tensor] = None, key_padding_mask: Optional[Tensor] = None,
                attn_mask: Optional[Tensor] = None) -> Tensor:

        # Multi-Head attention sublayer
        if self.use_freq_filter:
            src = self.freq_filter(src)
        res = src
        if self.pre_norm:
            src = self.norm_attn(src)
        ## Multi-Head attention

        if self.res_attention:
            src, attn, scores = self.self_attn(src, src, src, prev, key_padding_mask=key_padding_mask,
                                                attn_mask=attn_mask)
        else:
            src, attn = self.self_attn(src, src, src, key_padding_mask=key_padding_mask, attn_mask=attn_mask)

        if self.store_attn:
            self.attn = attn

        ## Add & Norm
        src = res + self.dropout_attn(src)  # Add: residual connection with residual dropout

        if not self.pre_norm:
            src = self.norm_attn(src)
        res = src
        # Feed-forward sublayer
        if self.pre_norm:
            src = self.norm_ffn(src)

        ## Position-wise Feed-Forward
        src = self.ff(src)

        ## Add & Norm
        src = res + self.dropout_ffn(src) # Add: residual connection with residual dropout
        # src = src + self.se_block(src)
        if not self.pre_norm:
            src = self.norm_ffn(src)

        if self.res_attention:
            return src, scores
        else:
            return src


