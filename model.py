import torch
import torch.nn as nn
import functools
from torch.nn import init
import math


class netD(nn.Module):
    """
    Discriminator: a five layer convolutional neural network
    """
    def __init__(self, image_size=128, conv_dim=64, c_dim=5, repeat_num=5):
        super(netD, self).__init__()
        layers = [nn.Conv2d(2, conv_dim, kernel_size=4, stride=2, padding=1), nn.LeakyReLU(inplace=True)]
        curr_dim = conv_dim
        for i in range(1, repeat_num):
            layers.append(nn.Conv2d(curr_dim, curr_dim * 2, kernel_size=4, stride=2, padding=1))
            layers.append(nn.LeakyReLU(inplace=True))
            curr_dim *= 2
        kernel_size = int(image_size / 2 ** repeat_num)
        self.main = nn.Sequential(*layers)
        self.conv1 = nn.Conv2d(curr_dim, 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(curr_dim, c_dim, kernel_size=kernel_size, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            if isinstance(m, nn.InstanceNorm2d) and m.bias is not None:
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, y):
        x = torch.cat([x, y], dim=1)
        h = self.main(x)
        out_src = self.conv1(h)
        out_cls = self.conv2(h)
        return out_src, out_cls.view(out_cls.size(0), out_cls.size(1))


def define_G1(norm='batch', init_type='normal', init_gain=0.02):

    norm_layer = get_norm_layer(norm_type=norm)
    net = Unet1(norm_layer=norm_layer)

    return init_net(net, init_type, init_gain)


def define_G2(norm='batch', init_type='normal', init_gain=0.02):

    norm_layer = get_norm_layer(norm_type=norm)
    net = Unet2(norm_layer=norm_layer)

    return init_net(net, init_type, init_gain)


class CrossAttention(nn.Module):
    """
    Define cross-attention in the IMF module
    """

    def __init__(self, dim_q, dim_kv):
        super().__init__()
        self.dim_q = dim_q
        self.q = nn.Linear(dim_q, dim_q, bias=False)  # dim_q -> 320
        self.k = nn.Linear(dim_kv, dim_q, bias=False)  # dim_kv -> 768
        self.v = nn.Linear(dim_kv, dim_q, bias=False)
        self.out = nn.Linear(dim_q, dim_q)

    def forward(self, q, kv):
        # Obtain three qkv matrices through linear operation
        q = self.q(q)  # [1, 4096, 320] -> [1, 4096, 320]
        k = self.k(kv)  # [1, 77, 768] -> [1, 77, 320]
        v = self.v(kv)  # [1, 77, 768] -> [1, 77, 320]

        # Defining the deformation function of qkv matrix and splitting it to obtain multi head attention
        def reshape(x):
            b, lens, dim = x.shape  # x -> [1, 4096, 320]
            x = x.reshape(b, lens, 8, dim // 8)  # [1, 4096, 320] -> [1, 4096, 8, 40]
            x = x.transpose(1, 2)  # [1, 4096, 8, 40] -> [1, 8, 4096, 40]
            x = x.reshape(b * 8, lens, dim // 8)  # [1, 8, 4096, 40] -> [8, 4096, 40]
            return x

        # Transform the qkv matrix
        q = reshape(q)  # [1, 4096, 320] -> [8, 4096, 40]
        k = reshape(k)  # [1, 77, 320] -> [8, 77, 40]
        v = reshape(v)  # [1, 77, 320] -> [8, 77, 40]

        # softmax(q*k) [8, 4096, 40] * [8, 40, 77] -> [8, 4096, 77]
        atten = torch.baddbmm(torch.empty(q.shape[0], q.shape[1], k.shape[1], device=q.device), q, k.transpose(1, 2),
                              beta=0, alpha=(self.dim_q // 8) ** -0.5, )
        atten = atten.softmax(dim=-1)

        # atten*v [8, 4096, 77] * [8, 77, 40] -> [8, 4096, 40]
        atten = atten.bmm(v)

        # Define an attention transformation function that synthesizes the attention of n heads into one
        def reshape(x):
            b, lens, dim = x.shape  # x -> [8, 4096, 40]
            x = x.reshape(b // 8, 8, lens, dim)  # [8, 4096, 40] -> [1, 8, 4096, 40]
            x = x.transpose(1, 2)  # [1, 8, 4096, 40] -> [1, 4096, 8, 40]
            x = x.reshape(b // 8, lens, dim * 8)  # [1, 4096, 320]
            return x

        # After synthesizing attention, put it into the out linear operation layer to obtain the final output [8, 4096, 40] -> [1, 4096, 320] -> [1, 4096, 320]
        atten = reshape(atten)
        atten = self.out(atten)

        return atten


class IMF(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.dim = dim

        # in
        self.norm_in = nn.GroupNorm(num_groups=32, num_channels=dim, eps=1e-6, affine=True)
        self.cnn_in = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)

        # atten
        self.norm_atten0 = nn.LayerNorm(dim, elementwise_affine=True)
        self.atten1 = CrossAttention(dim, dim)
        self.norm_atten1 = nn.LayerNorm(dim, elementwise_affine=True)
        self.atten2 = CrossAttention(dim, 1280)

        # act
        self.norm_act = nn.LayerNorm(dim, elementwise_affine=True)
        self.fc0 = nn.Linear(dim, dim * 8)
        self.act = nn.GELU()
        self.fc1 = nn.Linear(dim * 4, dim)

        # out
        self.cnn_out = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, q, kv):
        # Obtain image dimension data and save the original image
        b, _, h, w = q.shape
        res1 = q

        # The input part performs linear operations and deformations on q
        q = self.cnn_in(self.norm_in(q))  # [1, 320, 64, 64]
        q = q.permute(0, 2, 3, 1).reshape(b, h * w, self.dim)  # [1, 320, 64, 64] -> [1, 64, 64, 320] -> [1, 4096, 320]

        # The dimension of the attention part remains unchanged [1, 4096, 320]
        q = self.atten1(q=self.norm_atten0(q), kv=self.norm_atten0(q)) + q
        q = self.atten2(q=self.norm_atten1(q), kv=kv) + q

        res2 = q  # [1, 4096, 320]
        q = self.fc0(self.norm_act(q))  # [1, 4096, 320] -> [1, 4096, 2560]
        d = q.shape[2] // 2  # 1280
        q = q[:, :, :d] * self.act(q[:, :, d:])  # [1, 4096, 1280] * [1, 4096, 1280] -> [1, 4096, 1280]
        q = self.fc1(q) + res2  # [1, 4096, 1280] -> [1, 4096, 320]

        # Output
        q = q.reshape(b, h, w, self.dim).permute(0, 3, 1, 2).contiguous()  # [1, 4096, 320] -> [1, 64, 64, 320] -> [1, 320, 64, 64]
        q = self.cnn_out(q) + res1  # [1, 320, 64, 64]

        return q


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class SDB(nn.Module):
    def __init__(self, channels, norm_layer=nn.InstanceNorm2d):
        super(SDB, self).__init__()
        self.LeakyReLU = torch.nn.LeakyReLU(0.2, inplace=True)
        self.norm_layer_1 = norm_layer(channels)
        self.norm_layer_2 = norm_layer(channels)
        self.SelfAttention = SelfAttention(channels)

        self.Conv = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=(3, 3), padding=1)

    def forward(self, X):
        X_input = X
        X = self.Conv(X)
        X = self.norm_layer_1(X)
        X = self.LeakyReLU(X)
        X = torch.add(X_input, X)

        X = self.SelfAttention(X)
        X = self.norm_layer_2(X)
        X = self.LeakyReLU(X)
        X = torch.add(X_input, X)
        return X


class Unet1(nn.Module):

    def __init__(self, norm_layer=nn.BatchNorm2d):
        super(Unet1, self).__init__()

        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        self.in_label = nn.Sequential(nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
        self.in_img = nn.Sequential(nn.Conv2d(in_channels=1, out_channels=64, kernel_size=4, stride=2, padding=1, bias=use_bias))
        self.SDB5 = SDB(512)
        self.SDB4 = SDB(512)
        self.SDB3 = SDB(512)
        self.SDB2 = SDB(256)
        self.SDB1 = SDB(128)

        self.down1 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(128)
        )
        self.tf = IMF(128)
        self.down2 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(256)
        )
        self.down3 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down4 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down5 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )

        self.mid1 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
        )
        self.mid2 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )

        self.up1 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512),
            nn.Dropout(0.5)
        )
        self.up2 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512),
            nn.Dropout(0.5)
        )
        self.up3 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=256, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(256)
        )
        self.up4 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=512, out_channels=128, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(128)
        )
        self.up5 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=256, out_channels=64, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(64)
        )

        self.out = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=128, out_channels=1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, img, label):

        label = self.in_label(label)  # (b,1,320) -> (b,1,1280)
        img = self.in_img(img)  # (b,1,128,128) -> (b,64,64,64)

        down1 = self.down1(img)  # (b,64,64,64) -> (b,128,32,32)
        tf = self.tf(down1, label)
        down2 = self.down2(tf)  # (b,128,32,32) -> (b,256,16,16)
        down3 = self.down3(down2)  # (b,256,16,16) -> (b,512,8,8)
        down4 = self.down4(down3)  # (b,512,8,8) -> (b,512,4,4)
        down5 = self.down5(down4)  # (b,512,4,4) -> (b,512,2,2)

        mid1 = self.mid1(down5)  # (b,512,2,2) -> (b,512,1,1)
        mid2 = self.mid2(mid1)  # (b,512,1,1) -> (b,512,2,2)

        up1 = self.up1(torch.cat([self.SDB5(down5), mid2], dim=1))  # (b,512,2,2)+(b,512,2,2) -> (b,512,4,4)
        up2 = self.up2(torch.cat([self.SDB4(down4), up1], dim=1))  # (b,512,4,4)+(b,512,4,4) -> (b,512,8,8)
        up3 = self.up3(torch.cat([self.SDB3(down3), up2], dim=1))  # (b,512,8,8)+(b,512,8,8) -> (b,256,16,16)
        up4 = self.up4(torch.cat([self.SDB2(down2), up3], dim=1))  # (b,256,16,16)+(b,256,16,16) -> (b,128,32,32)
        up5 = self.up5(torch.cat([self.SDB1(down1), up4], dim=1))  # (b,128,32,32)+(b,128,32,32) -> (b,64,64,64)

        # 输出
        out = self.out(torch.cat([img, up5], dim=1))  # (b,64,64,64) -> (b,1,128,128)

        return mid1, out


class Unet2(nn.Module):

    def __init__(self, norm_layer=nn.BatchNorm2d):

        super(Unet2, self).__init__()

        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        self.in_label = nn.Sequential(nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
        self.in_img = nn.Sequential(nn.Conv2d(in_channels=1, out_channels=64, kernel_size=4, stride=2, padding=1, bias=use_bias))

        self.down1 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(128)
        )
        self.tf = IMF(128)
        self.down2 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(256)
        )
        self.down3 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down4 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down5 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )

        self.mid1 = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias)

        )
        self.mid2 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=512, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )

        self.up1 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512),
            nn.Dropout(0.5)
        )
        self.up2 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512),
            nn.Dropout(0.5)
        )
        self.up3 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=1024, out_channels=256, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(256)
        )
        self.up4 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=512, out_channels=128, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(128)
        )
        self.up5 = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=256, out_channels=64, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(64)
        )

        self.out = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(in_channels=128, out_channels=1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

        self.down2_shape = nn.Sequential(
            nn.LeakyReLU(0.2, False),
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down23 = nn.Sequential(
            nn.LeakyReLU(0.2, False),
            nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down234 = nn.Sequential(
            nn.LeakyReLU(0.2, False),
            nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.down2345 = nn.Sequential(
            nn.LeakyReLU(0.2, False),
            nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=2, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )
        self.mid1_shape = nn.Sequential(
            nn.LeakyReLU(0.2, False),
            nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1, bias=use_bias),
            norm_layer(512)
        )

    def forward(self, img, label):

        label = self.in_label(label)  # (b,1,320) -> (b,1,1280)
        img = self.in_img(img)  # (b,1,128,128) -> (b,64,64,64)

        down1 = self.down1(img)  # (b,64,64,64) -> (b,128,32,32)
        tf = self.tf(down1, label)
        down2 = self.down2(tf)  # (b,128,32,32) -> (b,256,16,16)
        down3 = self.down3(down2)  # (b,256,16,16) -> (b,512,8,8)
        down4 = self.down4(down3)  # (b,512,8,8) -> (b,512,4,4)
        down5 = self.down5(down4)  # (b,512,4,4) -> (b,512,2,2)

        down2_shape = self.down2_shape(down2)  # (b,256,16,16) -> (b,512,8,8)
        cat_down23 = torch.cat((down2_shape, down3), dim=1)  # (b,1024,8,8)
        down23 = self.down23(cat_down23)  # (b,512,8,8) -> (b,512,4,4)

        cat_down234 = torch.cat((down23, down4), dim=1)  # (b,1024,4,4)
        down234 = self.down234(cat_down234)  # (b,1024,4,4) -> (b,512,2,2)

        cat_down2345 = torch.cat((down234, down5), dim=1)  # (b,1024,2,2)
        down_final = self.down2345(cat_down2345)  # (b,1024,2,2) -> (b,512,2,2)

        mid1 = self.mid1(down5)  # (b,512,2,2) -> (b,512,1,1)
        down_final_shape = self.mid1(down_final)
        mid2_shape = torch.cat([down_final_shape, mid1], dim=1)
        mid2 = self.mid1_shape(mid2_shape)    # (b,512,2,2)

        final_ft = torch.add(mid1, down_final_shape) / 2

        up1 = self.up1(torch.cat([down5, mid2], dim=1))  # (b,512,2,2)+(b,512,2,2) -> (b,512,4,4)
        up2 = self.up2(torch.cat([down4, up1], dim=1))  # (b,512,4,4)+(b,512,4,4) -> (b,512,8,8)
        up3 = self.up3(torch.cat([down3, up2], dim=1))  # (b,512,8,8)+(b,512,8,8) -> (b,256,16,16)
        up4 = self.up4(torch.cat([down2, up3], dim=1))  # (b,256,16,16)+(b,256,16,16) -> (b,128,32,32)
        up5 = self.up5(torch.cat([down1, up4], dim=1))  # (b,128,32,32)+(b,128,32,32) -> (b,64,64,64)

        out = self.out(torch.cat([img, up5], dim=1))  # (b,64,64,64) -> (b,1,128,128)

        return final_ft, out


def get_norm_layer(norm_type='instance'):

    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = None
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def init_net(net, init_type='normal', init_gain=0.02):

    init_weights(net, init_type, init_gain=init_gain)
    return net


def init_weights(net, init_type='normal', init_gain=0.02):

    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find(
                'BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    # print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


class MLP1(nn.Module):
    def __init__(self, num_i, num_o):
        super(MLP1, self).__init__()
        # self.input = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=num_i-1024+1)
        # self.input = nn.Conv1d(in_channels=num_i, out_channels=1024, kernel_size=3, padding=1)
        self.input = nn.Sequential(nn.Linear(num_i, 1024), nn.ReLU(), nn.Dropout(0.3))
        self.layer1 = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3))
        self.layer2 = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3))
        self.layer3 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.layer4 = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
        self.layer5 = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid(), nn.Dropout(0.3))
        self.output = nn.Sequential(nn.Linear(32, num_o), nn.Softmax(dim=1))

    def forward(self, x):
        x = self.input(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.output(x)
        return x


class MLP2(nn.Module):

    def __init__(self, num_i, num_o):
        super(MLP2, self).__init__()
        # self.input = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=num_i-1024+1)
        # self.input = nn.Conv1d(in_channels=num_i, out_channels=1024, kernel_size=3, padding=1)
        self.input = nn.Sequential(nn.Linear(num_i, 512), nn.ReLU(), nn.Dropout(0.3))
        self.layer1 = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3))
        self.layer2 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3))
        self.layer3 = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
        self.layer4 = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid(), nn.Dropout(0.3))
        self.output = nn.Sequential(nn.Linear(32, num_o), nn.Softmax(dim=1))

    def forward(self, x):
        x = self.input(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.output(x)
        return x


if __name__ == '__main__':
    torch.manual_seed(1)
    x = torch.rand((4, 1, 128, 128))
    c = torch.rand((4, 1, 320))
    g = define_G1(norm='instance')
    d = netD()
    h, y = g(x, c)
    f, cls = d(x, y)
    print(h.shape)
    print('generator output : ', y.shape)
    print('discriminator output : ', f.shape, cls.shape)
    print('generator params: %.2fMB' % (sum(p.numel() for p in g.parameters()) / (1024.0 * 1024) * 4))
    print('discriminator params: %.2fMB' % (sum(p.numel() for p in d.parameters()) / (1024.0 * 1024) * 4))
