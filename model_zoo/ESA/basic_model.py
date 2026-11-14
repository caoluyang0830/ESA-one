import torch
import torch.nn as nn
from torch.nn import init
import einops
from functools import partial
import torch.nn.functional as F
from einops.layers.torch import Rearrange
import argparse
from segment_anything import sam_model_registry
from .dct_util import DCT2x, IDCT2x
# from .utils_win import window_partitionx,window_reversex
import matplotlib.pyplot as plt
from matplotlib import cm
import os
import torchvision.utils as vutils


def make_model(args):
    return ESA(args)


#####################################################################
def default_conv(in_channelss, out_channels, kernel_size, bias=True):
    return nn.Conv2d(
        in_channelss, out_channels, kernel_size,
        padding=(kernel_size // 2), bias=bias)


def window_partitions(x, window_size):
    """
    Args:
        x: (B, C, H, W)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, C, window_size, window_size)
    """
    if isinstance(window_size, int):
        window_size = [window_size, window_size]
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size[0], window_size[0], W // window_size[1], window_size[1])
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size[0], window_size[1])
    return windows


def window_reverses(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, C, window_size, window_size)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, C, H, W)
    """
    # B = int(windows.shape[0] / (H * W / window_size / window_size))
    # print('B: ', B)
    # print(H // window_size)
    # print(W // window_size)
    if isinstance(window_size, int):
        window_size = [window_size, window_size]
    C = windows.shape[1]
    # print('C: ', C)
    x = windows.view(-1, H // window_size[0], W // window_size[1], C, window_size[0], window_size[1])
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, C, H, W)
    return x


pair = lambda x: x if isinstance(x, tuple) else (x, x)



class CFR(nn.Module):
    def __init__(self, conv=nn.Conv2d, n_feat=64, kernel_size=3, bias=True,
                 head_num=1, win_num_sqrt=16, window_size=16):
        super().__init__()


        self.attn1 = Branchaxi(conv=nn.Conv2d, n_feat=n_feat, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)
        self.attn2 = Branchcor(conv=nn.Conv2d, n_feat=n_feat, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)
        self.attn3 = Branchsag(conv=nn.Conv2d, n_feat=n_feat, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)

        self.last_conv = conv(n_feat*3, n_feat, kernel_size=3, padding=1, bias=bias)

    def forward(self, x):
        x_dct_idct1 = self.attn1(x)
        x_dct_idct2 = self.attn2(x)
        x_dct_idct3 = self.attn3(x)

        x_attn = self.last_conv(torch.cat([x_dct_idct1, x_dct_idct2, x_dct_idct3], dim=1))

        return x_attn


class Branchaxi(nn.Module):
    def __init__(self, conv=nn.Conv2d, n_feat=64, kernel_size=3, bias=True,
                 head_num=1, win_num_sqrt=16, window_size=16):
        super().__init__()

        self.win_num_sqrt = win_num_sqrt
        self.window_size = window_size
        self.norm = nn.LayerNorm(n_feat)
        # self.split_num = n_feat//4

        self.dct = DCT2x()
        self.conv = nn.Sequential(
            conv(n_feat, n_feat, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias)
        )
        self.idct = IDCT2x()

        self.attn1 = nn.Sequential(
        nn.Conv1d(win_num_sqrt**2, win_num_sqrt**2, kernel_size=1),
        nn.Linear(n_feat, n_feat),
        nn.Conv1d(win_num_sqrt**2, win_num_sqrt**2, kernel_size=1),
        nn.Linear(n_feat, n_feat),
    )


    def forward(self, x):
        b, c, h, w = x.shape
        x_dct = self.dct(x)
        x_dct = einops.rearrange(x_dct, 'b c h w -> b (h w) c')
        x_dct = self.norm(x_dct)
        x_dct = einops.rearrange(x_dct, 'b (h w) c -> b c h w', h=h, w=w)
        x_dct = self.conv(x_dct)

        x_dct_windows = window_partitions(x_dct, window_size=h // self.win_num_sqrt)  # [b,c,h,w]


        bi, ci, hi, wi = x_dct_windows.shape
        x_dct_windows = einops.rearrange(x_dct_windows, 'b c h w -> b (h w) c')
        # print('x_dct_windows: ', x_dct_windows.shape)
        x_dct_windows_attn1 = self.attn1(x_dct_windows)+x_dct_windows
        x_dct_windows1 = x_dct_windows_attn1
        x_dct_windows1 = einops.rearrange(x_dct_windows1, 'b (h w) c -> b c h w', h=hi, w=wi)
        x_dct_attn1 = window_reverses(x_dct_windows1, window_size=h // self.win_num_sqrt, H=h, W=w)
        x_dct_idct1 = self.idct(x_dct_attn1)

        return x_dct_idct1

class Branchsag(nn.Module):
    def __init__(self, conv=nn.Conv2d, n_feat=64, kernel_size=3, bias=True,
                 head_num=1, win_num_sqrt=16, window_size=16):
        super().__init__()

        self.win_num_sqrt = win_num_sqrt
        self.window_size = window_size
        self.norm = nn.LayerNorm(256)
        # self.split_num = n_feat//4

        self.dct = DCT2x()
        self.conv = nn.Sequential(
            conv(n_feat, n_feat, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias)
        )
        self.idct = IDCT2x()

        self.attn1 = nn.Sequential(
        nn.Conv1d(1024, 1024, kernel_size=1),
        nn.Linear(16, 16),
        nn.Conv1d(1024, 1024, kernel_size=1),
        nn.Linear(16, 16),
    )


    def forward(self, x):
        b, c, h, w = x.shape
        x_dct = self.dct(x)

        x_dct = einops.rearrange(x_dct, 'b c h w -> b (c w) h')
        x_dct = self.norm(x_dct)
        x_dct = einops.rearrange(x_dct, 'b (c w) h -> b c h w', h=h, w=w)
        x_dct = self.conv(x_dct)

        x_dct_windows = window_partitions(x_dct, window_size=h // self.win_num_sqrt)  # [b,c,h,w]


        bi, ci, hi, wi = x_dct_windows.shape
        x_dct_windows = einops.rearrange(x_dct_windows, 'b c h w -> b (c w) h')
        # print('x_dct_windows: ', x_dct_windows.shape)
        x_dct_windows_attn1 = self.attn1(x_dct_windows)+x_dct_windows
        x_dct_windows1 = x_dct_windows_attn1
        x_dct_windows1 = einops.rearrange(x_dct_windows1, 'b (c w) h -> b c h w', h=hi, w=wi)
        x_dct_attn1 = window_reverses(x_dct_windows1, window_size=h // self.win_num_sqrt, H=h, W=w)
        x_dct_idct1 = self.idct(x_dct_attn1)
        return x_dct_idct1

class Branchcor(nn.Module):
    def __init__(self, conv=nn.Conv2d, n_feat=64, kernel_size=3, bias=True,
                 head_num=1, win_num_sqrt=16, window_size=16):
        super().__init__()

        self.win_num_sqrt = win_num_sqrt
        self.window_size = window_size
        self.norm = nn.LayerNorm(256)
        # self.split_num = n_feat//4

        self.dct = DCT2x()
        self.conv = nn.Sequential(
            conv(n_feat, n_feat, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias),
            conv(n_feat, n_feat, 3, 1, 1, bias=bias)
        )
        self.idct = IDCT2x()

        self.attn1 = nn.Sequential(
        nn.Conv1d(1024, 1024, kernel_size=1),
        nn.Linear(16, 16),
        nn.Conv1d(1024, 1024, kernel_size=1),
        nn.Linear(16, 16),
    )


    def forward(self, x):
        b, c, h, w = x.shape
        x_dct = self.dct(x)
        x_dct = einops.rearrange(x_dct, 'b c h w -> b (c h) w')
        x_dct = self.norm(x_dct)
        x_dct = einops.rearrange(x_dct, 'b (c h) w -> b c h w', h=h, w=w)
        x_dct = self.conv(x_dct)

        x_dct_windows = window_partitions(x_dct, window_size=h // self.win_num_sqrt)  # [b,c,h,w]


        bi, ci, hi, wi = x_dct_windows.shape
        x_dct_windows = einops.rearrange(x_dct_windows, 'b c h w -> b (c h) w')
        # print('x_dct_windows: ', x_dct_windows.shape)
        x_dct_windows_attn1 = self.attn1(x_dct_windows)+x_dct_windows
        x_dct_windows1 = x_dct_windows_attn1
        x_dct_windows1 = einops.rearrange(x_dct_windows1, 'b (c h) w -> b c h w', h=hi, w=wi)
        x_dct_attn1 = window_reverses(x_dct_windows1, window_size=h // self.win_num_sqrt, H=h, W=w)
        x_dct_idct1 = self.idct(x_dct_attn1)
        return x_dct_idct1
class ESA_or(nn.Module):
    def __init__(self, args=None, conv=default_conv):
        super(ESA_or, self).__init__()
        self.args = args
        n_feats = args.n_feats  # 64
        self.num_feats = n_feats
        kernel_size = args.kernel_size  # 3

        self.in_slice = args.lr_slice_patch * 1
        out_slice = args.hr_slice_patch

        head_num = args.head_num
        win_num_sqrt = args.win_num_sqrt
        window_size = args.window_size
        self.head1 = CFR(conv=nn.Conv2d, n_feat=n_feats, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)
        self.head2 = CFR(conv=nn.Conv2d, n_feat=n_feats, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)
        self.head3 = CFR(conv=nn.Conv2d, n_feat=n_feats, kernel_size=kernel_size, bias=True
                                                   , head_num=head_num, win_num_sqrt=win_num_sqrt,
                                                   window_size=window_size)


        modules_tail = [
            conv(n_feats, n_feats, 1),
            nn.ReLU(),
            conv(n_feats, out_slice, 1)]
        self.tail = nn.Sequential(*modules_tail)

    def expand_tensor(self, tensor, in_slice, n_feats):
        repeat_times = (n_feats + in_slice - 1) // in_slice 
        return expanded_tensor[:, :n_feats, :, :]  


    def forward(self, x,sam_x,sam_use=False):
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous()

        # self.save_tensor_as_images(x, 'x_channel_')

        x_head = self.expand_tensor(x, self.in_slice, self.num_feats)
        if sam_use:
            # print(x_head.shape, sam_x.shape)
            x_head = x_head* sam_x+x_head
            x_head = (self.head1(x_head) * x_head + x_head)
            x_head = x_head* sam_x+x_head
            x_head = (self.head2(x_head) * x_head + x_head)
            x_head = x_head* sam_x+x_head
            x_head = (self.head3(x_head) * x_head + x_head)
        else:

            x_head = (self.head1(x_head) * x_head + x_head)

            x_head = (self.head2(x_head) * x_head + x_head)

            x_head = (self.head3(x_head) * x_head + x_head)

        out = self.tail(x_head)  # [bz,s,h,w]

        out[:, ::self.args.upscale] = x
        out = out.permute(0, 2, 3, 1).contiguous()

        return out


class ESA(nn.Module):
    def __init__(self, args=None, conv=default_conv):
        super(ESA, self).__init__()
        self.args = args
        in_slice = args.lr_slice_patch * 1
        out_slice = args.hr_slice_patch
        kernel_size = args.kernel_size
        self.esa = ESA_or(args)

        self.sam_args = self.parse_args()
        self.sam_model = sam_model_registry[self.sam_args.model_type](self.sam_args).to(self.sam_args.device)
        self.sam_model.eval()

        # self.init_x_sam=nn.Conv2d(in_slice,3,kernel_size,padding=kernel_size//2)
        self.shape_feature = nn.Sequential(
            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1),
            # 输出: [6, 128, 32, 32]
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1),
            # 输出: [6, 64, 64, 64]
            nn.ConvTranspose2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
            # 输出: [6, 32, 128, 128]
            nn.ConvTranspose2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1)
            # 输出: [6, 4, 256, 256]
        )

    def parse_args(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--image_size", type=int, default=256, help="image_size")
        parser.add_argument('--device', type=str, default='cuda')
        parser.add_argument("--model_type", type=str, default="vit_b", help="sam model_type")
        parser.add_argument("--sam_checkpoint", type=str,
                            default="../pretrain_model/sam_vit_b.pth",
                            help="sam checkpoint")
        parser.add_argument("--encoder_adapter", type=bool, default=False, help="use adapter")
        args = parser.parse_args()
        return args

    def forward(self, x):

        init_x = x.clone()
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous()
        sam_x = self.sam_model.image_encoder(x)
        sam_x = self.shape_feature(sam_x)
        out = self.esa(init_x, sam_x, sam_use=False)
        out_sam = self.esa(init_x, sam_x, sam_use=True)

        return out, out_sam


if __name__ == '__main__':
    import argparse

    args = argparse.Namespace()
    args.upscale = 2
    args.n_feats = 64
    args.kernel_size = 3
    args.res_scale = 1
    args.num_blocks = 16
    args.lr_slice_patch = 4
    args.hr_slice_patch = (args.lr_slice_patch - 1) * args.upscale + 1
    args.head_num = 1
    args.win_num_sqrt = 16
    args.n_size = 256

    gpy_id = 0
    model = ESA(args).cuda(gpy_id)
    x = torch.ones(1, args.n_size, args.n_size, args.lr_slice_patch).cuda(gpy_id)
    y = torch.ones(1, args.n_size, args.n_size, args.hr_slice_patch).cuda(gpy_id)
    pred = model(x)
    print(pred.shape)
