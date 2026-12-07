"""Count high-brightness rectangular shipping labels in one camera frame."""
import cv2
import numpy as np


MAX_PROCESSING_SIDE = 1600


def _resize_for_processing(image):
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= MAX_PROCESSING_SIDE:
        return image, 1.0
    scale = MAX_PROCESSING_SIDE / longest
    resized = cv2.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def count_white_labels(image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("图片无法解码，请重新拍照")
    source_height, source_width = image.shape[:2]
    image, scale = _resize_for_processing(image)
    height, width = image.shape[:2]
    image_area = height * width

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    white = ((saturation <= 70) & (value >= 160)).astype(np.uint8) * 255

    kernel_size = max(3, round(min(height, width) * 0.008))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    white = cv2.morphologyEx(
        white,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )

    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum_area = image_area * 0.002
    maximum_area = image_area * 0.45
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not minimum_area <= area <= maximum_area:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if box_width < 28 or box_height < 20:
            continue
        aspect_ratio = box_width / box_height
        if not 0.55 <= aspect_ratio <= 4.2:
            continue
        rectangularity = area / (box_width * box_height)
        if rectangularity < 0.70:
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if not 4 <= len(polygon) <= 8:
            continue
        region = hsv[y:y + box_height, x:x + box_width]
        if float(np.mean(region[:, :, 2])) < 175:
            continue
        touches_edges = sum((x <= 2, y <= 2, x + box_width >= width - 2, y + box_height >= height - 2))
        if touches_edges >= 3:
            continue

        inverse_scale = 1 / scale
        boxes.append({
            "x": round(x * inverse_scale),
            "y": round(y * inverse_scale),
            "width": round(box_width * inverse_scale),
            "height": round(box_height * inverse_scale),
            "confidence": round(min(0.99, rectangularity), 3),
        })

    boxes.sort(key=lambda box: (box["y"], box["x"]))
    return {
        "count": len(boxes),
        "boxes": boxes,
        "image": {"width": source_width, "height": source_height},
    }


def recognize_shipping_labels(image_bytes):
    """Return numbered candidates in the coordinate system of the uploaded photo."""
    source = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError("图片无法解码，请重新拍照")
    source_height, source_width = source.shape[:2]
    scale = min(1.0, 1800 / max(source_height, source_width))
    image = source if scale == 1.0 else cv2.resize(
        source, (round(source_width * scale), round(source_height * scale)), interpolation=cv2.INTER_AREA,
    )
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lightness, _, yellow = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    candidates = []
    # Paper remains close to neutral as lighting and film reflections change its brightness.
    # Larger openings remove the narrow strands of glare between neighboring labels.
    for yellow_limit, lightness_limit, opening in ((132, 89, 15), (136, 109, 15), (132, 143, 3), (136, 70, 15)):
        candidates.extend(_label_candidates(gray, lightness, yellow, yellow_limit, lightness_limit, opening))
    for angle in (-25, 25):
        forward = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        inverse = cv2.invertAffineTransform(forward)
        rotated = [cv2.warpAffine(channel, forward, (width, height)) for channel in (gray, lightness, yellow)]
        for score, (x, y, w, h) in _label_candidates(*rotated, 136, 70, 24, closing=12):
            corners = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]]) @ inverse.T
            left, top = np.maximum(0, np.floor(corners.min(axis=0))).astype(int)
            right, bottom = np.minimum((width, height), np.ceil(corners.max(axis=0))).astype(int)
            if left < right and top < bottom:
                candidates.append((score * 0.85, (int(left), int(top), int(right - left), int(bottom - top))))

    boxes = []
    for _, bounds in sorted(candidates, reverse=True):
        if any(_same_label(bounds, other) for other in boxes):
            continue
        boxes.append(bounds)
    boxes.sort(key=lambda box: (box[1], box[0]))
    result = []
    for number, (x, y, w, h) in enumerate(boxes, 1):
        left, top = round(x / scale), round(y / scale)
        right = min(source_width, round((x + w) / scale))
        bottom = min(source_height, round((y + h) / scale))
        result.append({
            "number": number, "x": left, "y": top,
            "width": right - left, "height": bottom - top,
        })
    return {"count": len(result), "boxes": result, "image": {"width": source_width, "height": source_height}}


def _label_candidates(gray, lightness, yellow, yellow_limit, lightness_limit, opening, closing=13):
    height, width = gray.shape
    unit = min(height, width) / 1280
    opening_size = max(3, round(opening * unit))
    closing_size = max(3, round(closing * unit))
    white = ((yellow < yellow_limit) & (lightness >= lightness_limit)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((opening_size, opening_size), np.uint8))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((closing_size, closing_size), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 0.002 <= area / (width * height) <= 0.045:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        occupancy = area / (w * h)
        if not 0.4 <= w / h <= 3.5 or occupancy < 0.55:
            continue
        if w < 75 * unit and h < 105 * unit:
            continue
        if (x == 0 or x + w == width) and w < 120 * unit:
            continue
        region_yellow = yellow[y:y + h, x:x + w]
        region_lightness = lightness[y:y + h, x:x + w]
        paper = np.mean((region_yellow < 137) & (region_lightness >= 80))
        if paper < 0.65:
            continue
        patch = gray[y:y + h, x:x + w]
        texture = max(_barcode_texture(patch), _barcode_texture(patch.T))
        if texture >= 0.36:
            yield (occupancy + paper + texture, (x, y, w, h))


def _barcode_texture(patch):
    # A barcode has runs of parallel dark-to-light edges across adjacent rows.
    dx = np.abs(cv2.Sobel(patch, cv2.CV_16S, 1, 0))
    dy = np.abs(cv2.Sobel(patch, cv2.CV_16S, 0, 1))
    stripes = ((dx >= 60) & (dx > dy * 2)).astype(np.float32)
    local = cv2.boxFilter(stripes, -1, (max(20, patch.shape[1] // 3), max(8, patch.shape[0] // 7)))
    return float(np.max(local))


def _same_label(first, second):
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    overlap_width = max(0, min(x + w, other_x + other_w) - max(x, other_x))
    overlap_height = max(0, min(y + h, other_y + other_h) - max(y, other_y))
    return overlap_width * overlap_height >= 0.55 * min(w * h, other_w * other_h)
