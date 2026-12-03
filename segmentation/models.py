"""U-Net (ResNet34 encoder) and SegFormer, both starting from ImageNet weights.

Both take Bx3xHxW images and return Bx104xHxW logits at the input resolution.
H and W must be multiples of 32.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34
from transformers import SegformerConfig, SegformerForSemanticSegmentation

NUM_CLASSES = 104
SEGFORMER = {  # variant: (depths, hidden sizes, decoder width)
    'b0': ([2, 2, 2, 2], [32, 64, 160, 256], 256),
    'b1': ([2, 2, 2, 2], [64, 128, 320, 512], 256),
    'b2': ([3, 4, 6, 3], [64, 128, 320, 512], 768),
}
MODEL_NAMES = ['unet'] + [f'segformer-{v}' for v in SEGFORMER]


def conv_block(inputs, outputs):
    layers = []
    for i in (inputs, outputs):
        layers += [nn.Conv2d(i, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.ModuleList([
            nn.Sequential(net.conv1, net.bn1, net.relu),   # 1/2,   64 channels
            nn.Sequential(net.maxpool, net.layer1),        # 1/4,   64
            net.layer2, net.layer3, net.layer4])           # 1/8, 1/16, 1/32: 128, 256, 512
        self.decoder = nn.ModuleList([
            conv_block(512 + 256, 256), conv_block(256 + 128, 128),
            conv_block(128 + 64, 64), conv_block(64 + 64, 64), conv_block(64, 32)])
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        skips = []
        for stage in self.encoder:
            x = stage(x)
            skips.append(x)
        skips.pop()  # the deepest output is the decoder input, not a skip
        for block in self.decoder:
            x = F.interpolate(x, scale_factor=2, mode='nearest')
            if skips:
                x = torch.cat([x, skips.pop()], 1)
            x = block(x)
        return self.head(x)

    def backbone_parameters(self):
        return self.encoder.parameters()


class SegFormer(nn.Module):
    def __init__(self, variant='b2', num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        depths, hidden, decoder = SEGFORMER[variant]
        config = SegformerConfig(depths=depths, hidden_sizes=hidden, decoder_hidden_size=decoder,
                                 num_labels=num_classes)
        if pretrained:  # ImageNet encoder only; the decoder starts untrained, as in U-Net
            self.net = SegformerForSemanticSegmentation.from_pretrained(f'nvidia/mit-{variant}', config=config)
        else:
            self.net = SegformerForSemanticSegmentation(config)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits  # 1/4 resolution
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)

    def backbone_parameters(self):
        return self.net.segformer.parameters()


def _make_contiguous(model):
    """Work around a PyTorch MPS error in SegFormer's backward pass ("view size is not compatible")."""
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear, nn.LayerNorm)):
            module.register_forward_pre_hook(lambda m, args: (args[0].contiguous(), *args[1:]))
            module.register_forward_hook(lambda m, args, out: out.contiguous())


def build_model(name, pretrained=True, device='cpu'):
    """`name` is one of MODEL_NAMES. Use pretrained=False when loading a trained checkpoint."""
    if name == 'unet':
        model = UNet(pretrained=pretrained)
    elif name in MODEL_NAMES:
        model = SegFormer(name.split('-')[1], pretrained=pretrained)
        if torch.device(device).type == 'mps':
            _make_contiguous(model)
    else:
        raise ValueError(f'Unknown model {name!r}; choose from {MODEL_NAMES}')
    return model.to(device)
