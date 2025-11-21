import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Dropout, Softmax, LayerNorm
from einops import rearrange, repeat
import math

class ConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super(ConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i == 0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != 'none':
                assert False
            ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x

class DownsamplingConvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(DownsamplingConvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x

class UpsamplingDeconvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(UpsamplingDeconvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x

class TokenLearner(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=(4,8,8), patch_size=(4,8,8), in_chans=1, embed_dim=256):
        super().__init__()
        num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1] * (img_size[2] // patch_size[2]))
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.map_in = nn.Sequential(nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),nn.GELU())

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

class CrossAttention(nn.Module):
    def __init__(self, num_heads, embedding_channels, attention_dropout_rate):
        super().__init__()
        self.KV_size = embedding_channels * num_heads
        self.num_heads = num_heads
        self.attention_head_size = embedding_channels
        self.q = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.k = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.v = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.psi = nn.InstanceNorm2d(1)
        self.softmax = Softmax(dim=3)
        self.out = nn.Linear(embedding_channels * self.num_heads, embedding_channels, bias=False)
        self.attn_dropout = Dropout(attention_dropout_rate)
        self.proj_dropout = Dropout(attention_dropout_rate)

    def multi_head_rep(self, x):
        new_x_shape = x.size()[:-1] + (self.num_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, emb1, emb2):
        q = self.q(emb1)
        k = self.k(emb2)
        v = self.v(emb2)

        mh_q = self.multi_head_rep(q).transpose(-1, -2)
        mh_k = self.multi_head_rep(k)
        mh_v = self.multi_head_rep(v).transpose(-1, -2)

        attn = torch.matmul(mh_q, mh_k)
        attn = self.attn_dropout(self.softmax(self.psi(attn)))
        attn = torch.matmul(attn, mh_v)

        attn = attn.permute(0, 3, 2, 1).contiguous()
        new_shape = attn.size()[:-2] + (self.KV_size,)
        attn = attn.view(*new_shape)

        out = self.out(attn)
        out = self.proj_dropout(out)
        return out

class AttentionBlock(nn.Module):
    def __init__(self, num_heads, embedding_channels, attention_dropout_rate):
        super().__init__()
        self.token_learner = TokenLearner(img_size=(4,8,8), patch_size=(4,8,8), in_chans=1, embed_dim=256)
        self.attn_norm = LayerNorm(embedding_channels, eps=1e-6)
        self.attn = CrossAttention(num_heads, embedding_channels, attention_dropout_rate)
        self.ffn_norm = LayerNorm(embedding_channels, eps=1e-6)
        self.map_out = nn.Sequential(nn.Conv3d(embedding_channels, embedding_channels, kernel_size=1, padding=0),
                                     nn.GELU())
        # 移除这里对_init_weights的调用，因为这个方法需要参数

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.normal_(m.bias, std=1e-6)
        elif isinstance(m, nn.Conv3d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x1, x2):
        b, c, d, h, w = x1.shape
        x1 = x1.contiguous().view(b*c, d, h, w).unsqueeze(1)
        x2 = x2.contiguous().view(b*c, d, h, w).unsqueeze(1)
        
        x1 = self.token_learner(x1)
        x2 = self.token_learner(x2)

        x1 = rearrange(x1, '(b c) 1 (d h w) -> b (d h w) c', b=b, c=c, d=d, h=h, w=w)
        x2 = rearrange(x2, '(b c) 1 (d h w) -> b (d h w) c', b=b, c=c, d=d, h=h, w=w)

        res1, res2 = x1, x2

        x1 = self.attn_norm(x1)
        x2 = self.attn_norm(x2)
        
        # Cross attention between x1 and x2
        out1 = self.attn(x1, x2)
        out2 = self.attn(x2, x1)
        
        out1 = out1 + res1
        out2 = out2 + res2

        out1 = self.ffn_norm(out1)
        out2 = self.ffn_norm(out2)

        B, n_patch, hidden = out1.size()
        out1 = out1.permute(0, 2, 1).contiguous().view(B, hidden, d, h, w)
        out2 = out2.permute(0, 2, 1).contiguous().view(B, hidden, d, h, w)
        
        out1 = self.map_out(out1)
        out2 = self.map_out(out2)

        return out1, out2

class EnhancedEncoder(nn.Module):
    def __init__(self, n_channels=1, n_filters=16, normalization='none', has_dropout=False):
        super(EnhancedEncoder, self).__init__()
        self.has_dropout = has_dropout

        self.block_one = ConvBlock(1, n_channels, n_filters, normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(n_filters, 2 * n_filters, normalization=normalization)

        self.block_two = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(n_filters * 2, n_filters * 4, normalization=normalization)

        self.block_three = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(n_filters * 4, n_filters * 8, normalization=normalization)

        self.block_four = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(n_filters * 8, n_filters * 16, normalization=normalization)

        self.block_five = ConvBlock(3, n_filters * 16, n_filters * 16, normalization=normalization)

        # 添加注意力模块
        self.attention_block = AttentionBlock(num_heads=2, embedding_channels=n_filters * 16, attention_dropout_rate=0.1)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def forward(self, input):
        x1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5 = self.block_five(x4_dw)
        
        # 应用注意力机制
        x5, _ = self.attention_block(x5, x5)
        
        if self.has_dropout:
            x5 = self.dropout(x5)

        return [x1, x2, x3, x4, x5]

class EnhancedDecoder(nn.Module):
    def __init__(self, n_classes=14, n_filters=16, normalization='none', has_dropout=False):
        super(EnhancedDecoder, self).__init__()
        self.has_dropout = has_dropout

        self.block_five_up = UpsamplingDeconvBlock(n_filters * 16, n_filters * 8, normalization=normalization)

        self.block_six = ConvBlock(3, n_filters * 8, n_filters * 8, normalization=normalization)
        self.block_six_up = UpsamplingDeconvBlock(n_filters * 8, n_filters * 4, normalization=normalization)

        self.block_seven = ConvBlock(3, n_filters * 4, n_filters * 4, normalization=normalization)
        self.block_seven_up = UpsamplingDeconvBlock(n_filters * 4, n_filters * 2, normalization=normalization)

        self.block_eight = ConvBlock(2, n_filters * 2, n_filters * 2, normalization=normalization)
        self.block_eight_up = UpsamplingDeconvBlock(n_filters * 2, n_filters, normalization=normalization)

        self.block_nine = ConvBlock(1, n_filters, n_filters, normalization=normalization)
        self.out_conv = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def forward(self, features):
        x1, x2, x3, x4, x5 = features

        x5_up = self.block_five_up(x5)
        x5_up = x5_up + x4

        x6 = self.block_six(x5_up)

        x6_up = self.block_six_up(x6)
        x6_up = x6_up + x3

        x7 = self.block_seven(x6_up)
        x7_up = self.block_seven_up(x7)
        x7_up = x7_up + x2

        x8 = self.block_eight(x7_up)
        x8_up = self.block_eight_up(x8)
        x8_up = x8_up + x1

        x9 = self.block_nine(x8_up)
        if self.has_dropout:
            x9 = self.dropout(x9)

        out = self.out_conv(x9)
        return out

class ComplexNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=14, n_filters=16, normalization='none', has_dropout=False):
        super(ComplexNet, self).__init__()
        self.encoder = EnhancedEncoder(n_channels, n_filters, normalization, has_dropout)
        self.decoder = EnhancedDecoder(n_classes, n_filters, normalization, has_dropout)

    def forward(self, x):
        features = self.encoder(x)
        out = self.decoder(features)
        return out