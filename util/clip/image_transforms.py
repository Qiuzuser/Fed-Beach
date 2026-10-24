"""PIL ColorJitter with the original uint8 hue wrap, also on NumPy 2.

torchvision 0.18 casts a negative Python scalar directly to np.uint8, which
NumPy 2 rejects. Keep PIL HSV arithmetic and the exact sampling/order used by
ColorJitter; only make modulo-256 conversion explicit.
"""
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F


def adjust_hue_compat(image, hue_factor):
    if not isinstance(image, Image.Image):
        return F.adjust_hue(image, hue_factor)
    if not -.5 <= hue_factor <= .5:
        raise ValueError('hue_factor must be in [-0.5, 0.5]')
    if image.mode in {'L', '1', 'I', 'F'}:
        return image
    hue, saturation, value = image.convert('HSV').split()
    shifted = ((np.asarray(hue, dtype=np.int16) + int(hue_factor * 255)) % 256).astype(np.uint8)
    return Image.merge('HSV', (Image.fromarray(shifted), saturation, value)).convert(image.mode)


class CompatibleColorJitter(transforms.ColorJitter):
    def forward(self, image):
        order, brightness, contrast, saturation, hue = self.get_params(
            self.brightness, self.contrast, self.saturation, self.hue)
        for index in order:
            if index == 0 and brightness is not None:
                image = F.adjust_brightness(image, brightness)
            elif index == 1 and contrast is not None:
                image = F.adjust_contrast(image, contrast)
            elif index == 2 and saturation is not None:
                image = F.adjust_saturation(image, saturation)
            elif index == 3 and hue is not None:
                image = adjust_hue_compat(image, hue)
        return image
