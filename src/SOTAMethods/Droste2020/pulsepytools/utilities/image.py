
import cv2
import numpy as np
from matplotlib.pyplot import cm


def get_sub_bbox(img_bbox, bbox, tozero=False):
    """Convert one bbox to the coordinates of a larger bbox.

    bbox must be entirely within img_bbox.

    Args:
        img_bbox: The larger bounding box in img coordinates.
        bbox: The smaller bbox which will be converted.

    Returns:
        The converted bbox
    """
    bbox = list(bbox)
    bbox[0] -= img_bbox[0]
    bbox[2] -= img_bbox[0]
    bbox[1] -= img_bbox[1]
    bbox[3] -= img_bbox[1]
    if tozero:
        bbox = [max(0, coord) for coord in bbox]
    return bbox


def rescale_np(array):
        amin = np.amin(array)
        return (array - amin) / (np.amax(array) - amin)


def mat2bgr_float(img, alpha=0.0):
    return cv2.cvtColor(np.float32(img) / np.amax(img) * alpha,
                        cv2.COLOR_GRAY2BGR)


def overlay_heatmap(frame_img, saliency_map, alpha=0.6, rescale=False,
                    resize=False, alpa_power=0.25,
                    # colormap=cv2.COLORMAP_PARULA):
                    colormap='inferno'):
    if resize:
        size = frame_img.shape[1], frame_img.shape[0]
        saliency_map = cv2.resize(saliency_map, size)
    if rescale:
        saliency_map = rescale_np(saliency_map)
        frame_img = rescale_np(frame_img)
        frame_img = np.uint8(frame_img * 255)

    if isinstance(colormap, str):
        # Matplotlib
        frame_img = np.float32(frame_img)
        if frame_img.ndim == 2:
            frame_img = np.repeat(frame_img[:,:,None], 3, axis=2)
        heatmap = cm.get_cmap(colormap)(saliency_map)[:,:,:3]
        saliency_map = np.power(saliency_map, alpa_power)
        frame_img = (1 - saliency_map[:,:,None] * alpha) * frame_img +\
                    saliency_map[:,:,None] * alpha * 255 * heatmap
        frame_img = np.uint8(frame_img)

    elif isinstance(colormap, int):
        if frame_img.ndim == 2:
            frame_img = cv2.cvtColor(frame_img, cv2.COLOR_GRAY2BGR)
        # OpenCV
        heatmap = np.uint8(saliency_map.copy() * 255)
        saliency_map = mat2bgr_float(saliency_map, alpha=alpha)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        heatmap = cv2.multiply(heatmap, saliency_map, dtype=cv2.CV_8UC3)
        frame_img = cv2.multiply(frame_img, 1.0 - saliency_map,
                                 dtype=cv2.CV_8UC3)
        frame_img = cv2.add(frame_img, heatmap)
        if rescale:
            frame_img = rescale_np(np.float32(frame_img))
        frame_img = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)

    return frame_img


def make_gaussian(size, fwhm=2/3, center=None, norm=True):
    """ Make a gaussian kernel.
    size is the length of each side of the kernel
    fwhm is full-width-half-maximum, which
    can be thought of as an effective radius.

    Example:
        >>> g_2d = make_gaussian((14, 18))
    """

    if center is None:
        x0 = size[0] // 2
        y0 = size[1] // 2
    else:
        x0 = center[0]
        y0 = center[1]

    x = (np.arange(0, size[0], 1, float).reshape((-1, 1)) - x0) / size[0]
    y = (np.arange(0, size[1], 1, float).reshape((1, -1)) - y0) / size[1]

    g = np.exp(-4 * np.log(2) * (x ** 2 + y ** 2) / fwhm ** 2)
    if norm:
        g = g / np.sum(g)
    return g
