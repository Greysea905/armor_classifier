"""3/4/sentry 均为小板;复用部署工程提供的 v2 透视几何。"""
from classifier_preprocess import crop_number

CROP_VERSION = 'v2-small-only-26x32'


def extract_number(img, corners, size=0):
    """始终以小板几何重新提取,不接受宽图裁剪分支。"""
    if size != 0:
        raise ValueError('3/4/sentry are small plates; size must be 0')
    return crop_number(img, corners, 0)
