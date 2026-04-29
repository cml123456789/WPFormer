__all__ = ['WPFormer']

# Cell
from typing import Optional

import pywt
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from scipy.fft import rfft
import numpy as np
import torch.fft
import math
from typing import Callable, Optional
from einops import rearrange
from layers.RevIN import RevIN
from layers.Conv_Blocks import Inception_Block_V1
from layers.encoders import TSTiEncoder, TSTEncoder, TSTEncoderLayer
from utils.tools import series_decomp

# 新增 import
from pytorch_wavelets import DWT1DForward
# already have: import torch.nn.functional as F

class WaveletBlock(nn.Module):
    """
    GPU 小波（多尺度） -> 输出 multi_scale_feats list 和 multi_scale_preds list
    multi_scale_feats[s]: [B, N, d_model, T]  (可直接用于时域融合或 attention bias)
    multi_scale_preds[s]: [B, N, pred_len]  (用于 Head 的注意力融合)
    """
    def __init__(self, d_model, pred_len=96, num_scales=2, wavelet='db4', device=None,flag=0):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.num_scales = num_scales
        self.wavelet = wavelet
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 一个 J=1 的 DWT module, 我们通过循环来做多尺度
        self.dwt1 = DWT1DForward(J=1, wave=wavelet).to(self.device)

        # 把小波单通道（低频）投影到 d_model（使用 1x1 Conv1d）
        self.scale_proj = nn.ModuleList([
            nn.Conv1d(in_channels=1, out_channels=d_model, kernel_size=1)
            for _ in range(num_scales)
        ])
        self.high_proj = nn.ModuleList([nn.Conv1d(1, d_model, kernel_size=1) for _ in range(num_scales)])

        # 小波尺度 -> 预测映射
        self.out_proj = nn.Linear(d_model, pred_len)
        self.flag = flag

    def forward(self, x):
        # x: [B, N, T]
        B, N, T = x.shape
        device = x.device

        c = x  # 初始信号
        multi_feats = []
        multi_preds = []

        for s in range(self.num_scales):
            # pad to even length if needed (DWT 要求长度可偶数)
            L = c.size(-1)
            if L % 2 == 1:
                c = F.pad(c, (0, 1))  # pad at end
                L += 1

            # DWT 一层: Yl (low), Yh (list)
            Yl, Yh = self.dwt1(c)  # Yl: [B, N, L//2], Yh: list of length 1, each [B, N, L//2]
            if self.flag != 0:
                # scale=0：取高频（短期波动，如ETTm1的15分钟）
                curr_feat = Yh[0]  # 不再丢弃高频！
            else:
                # scale=1：取低频（长期周期，如24小时）
                curr_feat = Yl

            # upsample low back to original T so shapes align
            low_r = curr_feat.reshape(B * N, 1, curr_feat.size(-1))                     # [B*N, 1, Ls]
            low_up = F.interpolate(low_r, size=T, mode='linear', align_corners=False)  # [B*N,1,T]

            # project to d_model
            if self.flag != 0:
                feat= self.high_proj[s](low_up)
            else:
                feat = self.scale_proj[s](low_up)   # [B*N, d_model, T]
            feat = feat.view(B, N, self.d_model, T)  # [B, N, d_model, T]

            # record
            multi_feats.append(feat)

            # produce a per-scale prediction: take last time-step representation and linear-project
            last_vec = feat[:, :, :, -1]  # [B, N, d_model]
            pred = self.out_proj(last_vec)  # [B, N, pred_len]
            multi_preds.append(pred)

            # iterate to next scale using the low-frequency as input
            c = Yl

        return multi_feats, multi_preds




class ResidualFreqToken(nn.Module):
    """短期残差+频域增强模块（保持不变）"""

    def __init__(self, init_gate=0.5):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(init_gate))

    def forward(self, x):
        delta = x[:, :, 1:] - x[:, :, :-1]
        delta = torch.cat([torch.zeros_like(delta[:, :, :1]), delta], dim=-1)
        out = x + torch.sigmoid(self.gate) * delta
        return out





class WPFormerBackbone(nn.Module):
    def __init__(self, configs, **kwargs):
        super(WPFormerBackbone, self).__init__()

        # Load parameters from configs
        self.data = configs.data
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = configs.patch_len
        self.d_model = configs.d_model
        self.enc_in = configs.enc_in
        self.add = configs.add
        self.affine = configs.affine
        self.head_dropout = configs.head_dropout
        self.subtract_last = configs.subtract_last
        self.revin_layer = RevIN(self.enc_in, affine=self.affine, subtract_last=self.subtract_last)
        self.conv_blocks = nn.ModuleList()
        self.backbone = nn.ModuleList()
        self.n_layers = configs.e_layers
        self.n_heads = configs.n_heads
        self.d_ff = configs.d_ff
        self.attn_dropout = configs.attn_dropout
        self.kwargs = kwargs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.flatten = nn.Flatten(start_dim=2)
        self.linear = nn.Linear(self.seq_len, self.pred_len).to(self.device)
        self.dropout = configs.dropout
        self.dropout1 = nn.Dropout(self.head_dropout)
        self.act = 'gelu'
        self.norm = 'BatchNorm'
        self.key_padding_mask = 'auto'
        self.padding_var = None
        self.attn_mask = None
        self.res_attention = True
        self.pre_norm = False
        self.store_attn = False
        self.pe = 'zeros'
        self.learn_pe = True
        self.verbose = False
        self.patch_len = configs.patch_len
        self.batch = configs.batch_size
        # Define period_list and period_len

        self.period_list = configs.period_list
        self.top_k = len(self.period_list)
        self.period_len = [math.ceil(self.seq_len / i) for i in self.period_list]
        # Define kernel_list and stride_list
        # Define kernel_list and stride_list
        self.kernel_list = [(n, self.patch_len[i]) for i, n in enumerate(self.period_len)]
        self.stride_list = self.kernel_list

        # # Define dim_list and tokens_list
        self.dim_list = [k[0] * k[1] for k in self.kernel_list]
        self.tokens_list = [
            (self.period_len[i] // s[0]) *
            ((math.ceil(self.period_list[i] / k[1]) * k[1] - k[1]) // s[1] + 1)
            for i, (k, s) in enumerate(zip(self.kernel_list, self.stride_list))
        ]

        self.deform_config = {
            'kernel_sizes': 7,  # 动态偏移范围
            'n_groups': 4,  # 分组数
            'no_off': False,  # 无偏移模式
            'rpb': True  # 相对位置偏置
        }

        self.conv2D = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, self.dim_list[i], kernel_size=k, stride=s).to(self.device),
            )
            for i, (k, s) in enumerate(zip(self.kernel_list, self.stride_list))
        ])


        self.backbone = nn.ModuleList([nn.Sequential(
            TSTiEncoder(self.enc_in, patch_num=token, patch_len=self.dim_list[i], max_seq_len=self.seq_len,
                        n_layers=self.n_layers, d_model=self.d_model, n_heads=self.n_heads, d_k=None, d_v=None,
                        d_ff=self.d_ff, norm=self.norm, attn_dropout=self.attn_dropout, head_dropout=self.head_dropout,
                        dropout=self.dropout,
                        act=self.act,
                        key_padding_mask=self.key_padding_mask, padding_var=self.padding_var, attn_mask=self.attn_mask,
                        res_attention=self.res_attention, pre_norm=self.pre_norm, store_attn=self.store_attn,
                        pe=self.pe,
                        learn_pe=self.learn_pe, verbose=self.verbose, use_deformable=True,  # 传递标志
                        deform_config=self.deform_config, **self.kwargs).to(self.device),
            nn.Flatten(start_dim=-2).to(self.device),
            nn.Linear(self.tokens_list[i] * self.d_model, self.seq_len).to(self.device)
            if self.tokens_list[i] * self.d_model != self.seq_len else nn.Identity().to(self.device)
        ) for i, token in enumerate(self.tokens_list)])



        self.to(self.device)  # Move the entire model to the specified device
        self.weights = nn.Parameter(torch.randn(self.batch, 2))  # Random initialization
        self.heatmap_to_pred = nn.Conv1d(in_channels=self.seq_len, out_channels=self.pred_len, kernel_size=1).to(
            self.device)
        self.delta_token = ResidualFreqToken(init_gate=0.5)
        self.wavelet_scales = 1
        self.flag = 0
        self.wavelet_block = WaveletBlock(d_model=self.d_model, pred_len=self.pred_len,
                                          num_scales=self.wavelet_scales, wavelet='db4',
                                          device=self.device, flag=self.flag)  # device 会自动切换

        self.wavelet_res_proj = nn.ModuleList([
            nn.Conv1d(in_channels=self.d_model, out_channels=1, kernel_size=1)
            for _ in range(self.wavelet_scales)
        ])
        self.head = WaveletTimeAttentionHead(context_window=self.seq_len,
                                             num_period=self.top_k,
                                             target_window=self.pred_len,
                                             num_wavelet_scales=self.wavelet_scales,
                                             head_dropout=self.head_dropout).to(self.device)

    def forward(self, x):  # x: [B, N, T]

        x = x.to(self.device)
        B, N, T = x.size()
        x = x.permute(0, 2, 1)  # [B, T, N]
        # Period_list, Period_length, weights = FFT_for_Period(x, self.top_k)
        # Forward pass through the model
        x = self.revin_layer(x, 'norm').to(self.device)

        x = x.permute(0, 2, 1)  # [B, N, T]
        x=self.delta_token(x)
        multi_feats, multi_preds = self.wavelet_block(x)


        res = []
        for i, (period, (kernel_height, kernel_width)) in enumerate(zip(self.period_list, self.kernel_list)):


            # --- reshape & pad --- #
            if x.shape[2] % period != 0:
                pad1 = nn.ConstantPad1d((0, period - x.shape[2] % period), 0)
                padded_X = pad1(x).to(self.device)
                padded_X = padded_X.reshape(B, N, padded_X.shape[2] // period, period)
            else:
                padded_X = x.reshape(B, N, x.shape[2] // period, period)

            if period % kernel_width != 0:
                pad2 = nn.ConstantPad1d((0, kernel_width - period % kernel_width), 0)
                out = pad2(padded_X).to(self.device)
            else:
                out = padded_X  # [B, N, patch, periods]
            # --- choose scale and get multi-scale feat --- #
            scale_idx = 0
            wave_feat = multi_feats[scale_idx]


            B_, N_, D, T0 = wave_feat.shape
            w = wave_feat.reshape(B_ * N_, D, T0)


            w_proj = self.wavelet_res_proj[scale_idx](w)
            target_len = out.shape[-1]
            w_interp = F.interpolate(w_proj, size=target_len, mode='linear',
                                     align_corners=False)


            w_interp = w_interp.view(B, N, 1, target_len)


            out = out + w_interp
            # --- Conv2D & Flatten --- #
            out = out.reshape(out.shape[0] * out.shape[1], out.shape[2], out.shape[3])
            out = out.unsqueeze(-3)
            out = self.conv2D[i](out)
            out = self.flatten(out)
            out = rearrange(out, '(b n) d p -> b n d p', b=B)
            # --- Encoder (TSTiEncoder) --- #
            glo = self.backbone[i](out)
            fuse = glo
            res.append(fuse.to(self.device))
        z = self.head(res, multi_preds)

        combined = z

        combined = combined.permute(0, 2, 1)  # [B,Pred_len, N]
        combined = self.revin_layer(combined, 'denorm')
        combined = combined.permute(0, 2, 1)

        return combined



class Head(nn.Module):
    def __init__(self, context_window, num_period, target_window, head_dropout=0,
                 Concat=True):
        super().__init__()
        self.Concat = Concat
        self.linear = nn.Linear(context_window * (num_period if Concat else 1), target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        if self.Concat:
            x = torch.cat(x, dim=-1)
            x = self.linear(x)
        else:
            x = torch.stack(x, dim=-1)
            x = torch.mean(x, dim=-1)
            x = self.linear(x)
        x = self.dropout(x)
        return x

class Model(nn.Module):
    def __init__(self, configs, **kwargs):
        super().__init__()
        self.model = WPFormerBackbone(configs, **kwargs)

    def forward(self, batch_x, batch_x_mark=None, dec_inp=None, batch_y_mark=None, batch_y=None):
        x = batch_x.permute(0, 2, 1)
        x = self.model(x)
        x = x.permute(0, 2, 1)
        return x

class WaveletTimeAttentionHead(nn.Module):
    """
    base_head: 复用原 Head（把时域多周期结果映射到 pred_len）
    fusion_attn: 多头注意力把时域预测（Query）与小波多尺度预测（Key/Value）融合
    """
    def __init__(self, context_window, num_period, target_window, num_wavelet_scales=2, head_dropout=0.):
        super().__init__()
        # reuse existing simple head for time-only prediction
        self.base_head = Head(context_window, num_period, target_window, head_dropout)
        self.num_scales = num_wavelet_scales

        # MultiheadAttention expects embed_dim = target_window (pred_len)
        self.fusion_attn = nn.MultiheadAttention(embed_dim=target_window,
                                                 num_heads=min(4, self.num_scales) if self.num_scales>0 else 1,
                                                 dropout=head_dropout,
                                                 batch_first=True)

    def forward(self, x_time_list, wavelet_pred_list):
        """
        x_time_list: list of time-branch outputs (same as original Head input)
        wavelet_pred_list: list of per-scale small-wave predictions [B, N, pred_len]  (len=num_scales)
        """
        x_time = self.base_head(x_time_list)
        wave_pred = torch.stack(wavelet_pred_list, dim=1)
        wave_pred = wave_pred.permute(0, 2, 1, 3)
        B, N, T = x_time.shape

        # reshape for attention: query: [B*N, 1, T], key/value: [B*N, scales, T]
        q = x_time.reshape(B*N, 1, T)
        k = wave_pred.reshape(B*N, self.num_scales, T)
        v = k

        # MultiheadAttention needs (B,Seq,Embed) ; our embed = T and seq = scales for k/v — that's fine
        attn_out, attn_weights = self.fusion_attn(q, k, v)
        attn_out = attn_out.squeeze(1).reshape(B, N, T)
        fused = x_time + attn_out
        return fused