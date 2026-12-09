"""Count high-brightness rectangular shipping labels in one camera frame."""
from itertools import product
from statistics import median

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
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lightness, _, yellow = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    boxes = _detect_label_boxes(gray, lightness, yellow)
    if np.ptp(yellow) > 5:
        boxes = _recover_warm_labels(boxes, gray, lightness, yellow)
    boxes = _split_joined_labels(boxes, gray, lightness)
    _recover_local_contrast_labels(boxes, gray, lightness, yellow)
    _recover_grid_labels(boxes, gray, lightness, yellow)
    boxes = _filter_grid_outliers(boxes)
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


def _detect_label_boxes(gray, lightness, yellow):
    height, width = gray.shape
    has_color = np.ptp(yellow) > 5
    candidates = []
    faint_candidates = []
    # Paper remains close to neutral as lighting and film reflections change its brightness.
    # Larger openings remove the narrow strands of glare between neighboring labels.
    for yellow_limit, lightness_limit, opening, closing in (
        (132, 89, 15, 13), (136, 109, 15, 13), (132, 143, 3, 13), (136, 70, 15, 13),
        (144, 109, 3, 9), (132, 89, 23, 9),
    ):
        candidates.extend(_label_candidates(gray, lightness, yellow, yellow_limit, lightness_limit, opening, closing))
    # After a slight deskew, a directional opening can break narrow bridges between labels.
    for angle in (-25, 25, -9, 9):
        wide_rotation = abs(angle) == 25
        passes = ((136, 70, 24, 12),) if wide_rotation else ((140, 52, 23, 9), (132, 89, (24, 3), 7))
        forward = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        inverse = cv2.invertAffineTransform(forward)
        rotated = [cv2.warpAffine(channel, forward, (width, height)) for channel in (gray, lightness, yellow)]
        for settings in passes:
            for score, (x, y, w, h) in _label_candidates(*rotated, *settings):
                mapped = _unrotate_box((x, y, w, h), inverse, width, height)
                if mapped is not None:
                    angle_penalty = 1 - abs(angle) * .006
                    candidates.append((score * angle_penalty, mapped))
        faint_settings = (129, 151, 20, 7) if wide_rotation else (143, 110, 3, 7)
        for score, bounds in _label_candidates(*rotated, *faint_settings, faint_outline=True):
            mapped = _unrotate_box(bounds, inverse, width, height)
            if mapped is not None:
                faint_candidates.append((score, mapped))

    boxes = []
    for _, bounds in sorted(candidates, reverse=True):
        if any(_same_label(bounds, other) for other in boxes):
            continue
        if not _has_paper_boundary(bounds, lightness, yellow, has_color):
            continue
        boxes.append(bounds)
    _recover_label_boxes(boxes, gray, lightness, yellow, has_color)
    boxes = _filter_background_boxes(boxes, gray, lightness)
    _recover_faint_outlines(boxes, faint_candidates, lightness)
    return boxes


def _recover_warm_labels(base, gray, lightness, yellow):
    """Try alternate paper color thresholds and retain plausible additional labels."""
    candidates = [base]
    for offset in (6, 10, 14, 22):
        corrected = cv2.subtract(yellow, offset)
        boxes = _detect_label_boxes(gray, lightness, corrected)
        candidates.append([
            box for box in boxes
            if _bright_paper_sides(box, lightness) >= 3
            or _median_in_box(box, yellow) >= 131 + offset * .30
        ])

    best = max(candidates, key=len)
    minimum_replacement = 2 if len(base) < 2 else max(4, len(base) * 1.25 + 1)
    anchor = best if len(best) >= minimum_replacement else base
    if not anchor:
        return anchor
    typical_area = median(w * h for _, _, w, h in anchor)
    typical_paper_color = None
    if anchor is not base and len(anchor) >= 3:
        typical_paper_color = median(_median_in_box(box, yellow) for box in anchor)
        anchor = [
            box for box in anchor
            if box[2] * box[3] < 2.3 * typical_area
            and _bright_paper_sides(box, lightness) >= 2
            and _median_in_box(box, yellow) >= typical_paper_color - 5
        ]
    merged = list(anchor)
    for profile in candidates:
        for box in profile:
            x, y, w, h = box
            if not .56 * typical_area <= w * h <= 1.65 * typical_area:
                continue
            if any(_same_label(box, existing) for existing in merged):
                continue
            sides = _bright_paper_sides(box, lightness)
            if sides < (4 if anchor is base else 3):
                continue
            if typical_paper_color is not None and _median_in_box(box, yellow) < typical_paper_color - 5:
                continue
            radius = 3.45 if sides == 4 else 2.3
            if not any(
                (x + w / 2 - ax - aw / 2) ** 2 + (y + h / 2 - ay - ah / 2) ** 2
                <= radius ** 2 * typical_area for ax, ay, aw, ah in anchor
            ):
                continue
            support = sum(any(_same_label(box, other) for other in view) for view in candidates)
            if support >= 2:
                merged.append(box)
    return merged


def _median_in_box(bounds, channel):
    x, y, w, h = bounds
    return float(np.median(channel[y:y + h, x:x + w]))


def _recover_local_contrast_labels(boxes, gray, lightness, yellow):
    """Check for overlooked paper with the size and color of nearby labels."""
    if len(boxes) < 2:
        return

    anchors = tuple(boxes)
    typical_area = median(w * h for _, _, w, h in anchors)
    typical_lightness = median(_median_in_box(box, lightness) for box in anchors)
    typical_yellow = median(_median_in_box(box, yellow) for box in anchors)
    radius = 3.65 * np.sqrt(typical_area)
    margin = round(radius)
    height, width = gray.shape
    left = max(0, min(x for x, _, _, _ in anchors) - margin)
    top = max(0, min(y for _, y, _, _ in anchors) - margin)
    right = min(width, max(x + w for x, _, w, _ in anchors) + margin)
    bottom = min(height, max(y + h for _, y, _, h in anchors) + margin)
    local_light = lightness[top:bottom, left:right]
    local_yellow = yellow[top:bottom, left:right]
    local_height, local_width = local_light.shape
    centers = [(x + w / 2, y + h / 2) for x, y, w, h in anchors]
    candidates = {}
    rejected = set()
    closing_kernels = [cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)) for size in (5, 11)]
    for level in range(round(typical_lightness) - 40, round(typical_lightness) + 11, 10):
        bright = local_light >= level
        for color_limit in (round(typical_yellow) + 3, round(typical_yellow) + 8, None):
            paper = bright if color_limit is None else bright & (local_yellow < color_limit)
            mask = paper.astype(np.uint8) * 255
            for kernel in closing_kernels:
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    area = w * h
                    if not .60 * typical_area <= area <= 1.95 * typical_area or not .48 <= w / h <= 2.3:
                        continue
                    if cv2.contourArea(contour) < .62 * area:
                        continue
                    if min(x, y, local_width - x - w, local_height - y - h) < 2:
                        continue
                    bounds = (x + left, y + top, w, h)
                    if bounds in rejected:
                        continue
                    if bounds not in candidates:
                        cx, cy = x + left + w / 2, y + top + h / 2
                        if (
                            not any((cx - px) ** 2 + (cy - py) ** 2 <= radius ** 2 for px, py in centers)
                            or any(_same_label(bounds, box) for box in anchors)
                            or _bright_paper_sides(bounds, lightness) < 3
                            or abs(_median_in_box(bounds, yellow) - typical_yellow) > 10
                            or _median_in_box(bounds, lightness) < typical_lightness - 44
                        ):
                            rejected.add(bounds)
                            continue
                        patch = gray[y + top:y + top + h, x + left:x + left + w]
                        if max(_barcode_texture(patch), _barcode_texture(patch.T)) < .40:
                            rejected.add(bounds)
                            continue
                        candidates[bounds] = set()
                    candidates[bounds].add((level, color_limit))

    ranked = sorted(candidates, key=lambda box: (len(candidates[box]), box[2] * box[3]), reverse=True)
    for bounds in ranked:
        if any(_same_label(bounds, box) for box in boxes):
            continue
        support = set().union(*(evidence for box, evidence in candidates.items() if _same_label(bounds, box)))
        if len(support) >= 3:
            boxes.append(bounds)


def _recover_grid_labels(boxes, gray, lightness, yellow):
    """Use regular spacing to locate gaps, then require visible label edges and print."""
    if len(boxes) < 4:
        return
    for _ in range(2):
        anchors = tuple(boxes)
        candidates = []
        for center, size, origin in _grid_slots(anchors):
            candidates.extend(_fit_grid_label(center, size, origin, anchors, gray, lightness, yellow))
        for _, candidate in sorted(candidates, reverse=True):
            if not any(_same_label(candidate, box, overlap=.26) for box in boxes):
                boxes.append(candidate)
        if len(boxes) == len(anchors):
            break


def _grid_slots(boxes):
    centers = np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes])
    sizes = np.array([(w, h) for _, _, w, h in boxes])
    for index, (w, h) in enumerate(sizes):
        dx, dy = (centers - centers[index]).T
        similar = (
            (np.abs(dx) <= .31 * w)
            & (sizes[:, 0] >= .64 * w) & (sizes[:, 0] <= 1.48 * w)
            & (sizes[:, 1] >= .63 * h) & (sizes[:, 1] <= 1.5 * h)
        )
        for direction in (-1, 1):
            vertical_distance = dy * direction
            neighbors = np.flatnonzero(similar & (vertical_distance >= .82 * h) & (vertical_distance <= 1.55 * h))
            if not neighbors.size:
                continue
            spacing = vertical_distance[neighbors] + .75 * np.abs(dx[neighbors])
            nearest = neighbors[np.argmin(spacing)]
            position = 2 * centers[index] - centers[nearest]
            distance = np.abs(centers - position)
            if not np.any((distance[:, 0] <= .5 * w) & (distance[:, 1] <= .48 * h)):
                yield position, (sizes[index] + sizes[nearest]) / 2, boxes[index]


def _is_row_neighbor(first, second):
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    dx = abs(x + w / 2 - other_x - other_w / 2)
    dy = abs(y + h / 2 - other_y - other_h / 2)
    return (
        .78 * min(w, other_w) <= dx <= 2.2 * max(w, other_w)
        and dy <= .38 * max(h, other_h)
        and .60 <= w * h / (other_w * other_h) <= 1.66
    )


def _fit_grid_label(center, size, origin, boxes, gray, lightness, yellow):
    cx, cy = center
    w, h = size
    height, width = gray.shape
    left, right = max(0, round(cx - .92 * w)), min(width, round(cx + .92 * w))
    top, bottom = max(0, round(cy - .92 * h)), min(height, round(cy + .92 * h))
    if right - left < .65 * w or bottom - top < .65 * h:
        return
    inner_left, inner_right = max(0, round(cx - .28 * w)), min(width, round(cx + .28 * w))
    inner_top, inner_bottom = max(0, round(cy - .28 * h)), min(height, round(cy + .28 * h))
    if inner_right <= inner_left or inner_bottom <= inner_top:
        return
    columns = np.median(lightness[inner_top:inner_bottom, left:right], axis=0)
    rows = np.median(lightness[top:bottom, inner_left:inner_right], axis=1)
    color = _median_in_box(origin, yellow)
    brightness = _median_in_box(origin, lightness)
    horizontal = _paper_edge_pairs(columns, cx - left, w)
    vertical = _paper_edge_pairs(rows, cy - top, h)
    for (x, x2, horizontal_strength), (y, y2, vertical_strength) in product(horizontal, vertical):
        x, x2, y, y2 = x + left, x2 + left, y + top, y2 + top
        bounds = (x, y, x2 - x, y2 - y)
        if any(_same_label(bounds, box, overlap=.26) for box in boxes):
            continue
        if not any(_is_row_neighbor(bounds, box) for box in boxes):
            continue
        level = _median_in_box(bounds, lightness)
        if level < brightness - 68 or abs(_median_in_box(bounds, yellow) - color) > 10:
            continue
        # An overlapping document can mimic print but will often interrupt a paper edge.
        if _bright_paper_sides(bounds, lightness) < 4 or np.mean(lightness[y:y2, x:x2] >= level - 30) < .66:
            continue
        patch = gray[y:y2, x:x2]
        texture = max(_barcode_texture(patch), _barcode_texture(patch.T))
        if texture < .30:
            continue
        displacement = abs((x + x2) / 2 - cx) / w + abs((y + y2) / 2 - cy) / h
        strength = horizontal_strength + vertical_strength
        yield texture - .3 * displacement + .002 * strength, bounds


def _paper_edge_pairs(profile, center, span):
    """Find a brighter paper span with a dark-to-light and a light-to-dark edge."""
    reach = max(3, round(span * .09))
    middle = round(center)
    accumulated = np.concatenate(([0], np.cumsum(profile)))
    distances = np.arange(round(.20 * span), round(.81 * span) + 1)
    endpoints = []
    for direction in (-1, 1):
        points = middle + direction * distances
        points = points[(points >= reach) & (points + reach < len(profile))]
        gradients = -direction * (
            accumulated[points + reach] - 2 * accumulated[points] + accumulated[points - reach]
        ) / reach
        weights = gradients - 10 * np.abs(np.abs(points - middle) / span - .5)
        selected = []
        for index in np.argsort(weights)[::-1]:
            point, gradient = int(points[index]), float(gradients[index])
            if gradient >= 11 and all(abs(point - other) >= reach for other, _ in selected):
                selected.append((point, gradient))
            if len(selected) == 3:
                break
        endpoints.append(selected)
    for (start, rise), (end, fall) in product(*endpoints):
        if .58 * span <= end - start <= 1.27 * span:
            yield start, end, rise + fall


def _filter_grid_outliers(boxes):
    if len(boxes) < 11:
        return boxes
    centers = np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes])
    sizes = np.array([(w, h) for _, _, w, h in boxes])
    distance = np.abs(centers[:, None] - centers[None, :]) / np.maximum(sizes[:, None], sizes[None, :])
    dx, dy = distance[:, :, 0], distance[:, :, 1]
    neighbors = ((dx <= .40) & (dy <= 1.60)) | ((dx <= 1.75) & (dy <= .42))
    unseen = set(range(len(boxes)))
    largest = []
    while unseen:
        pending = [unseen.pop()]
        connected = []
        while pending:
            index = pending.pop()
            connected.append(index)
            linked = unseen.intersection(np.flatnonzero(neighbors[index]))
            unseen.difference_update(linked)
            pending.extend(linked)
        if len(connected) > len(largest):
            largest = connected
    if len(largest) < max(10, .85 * len(boxes)):
        return boxes

    typical_area = np.median(np.prod(sizes[largest], axis=1))
    margin = 1.15 * np.median(sizes[largest], axis=0)
    lower = np.min(centers[largest], axis=0) - margin
    upper = np.max(centers[largest], axis=0) + margin
    main_grid = set(largest)
    return [
        box for index, box in enumerate(boxes)
        if index in main_grid or box[2] * box[3] > .78 * typical_area
        or np.all((centers[index] >= lower) & (centers[index] <= upper))
    ]


def _split_joined_labels(boxes, gray, lightness):
    """Split a tall candidate at a dark seam when both sides retain barcode texture."""
    if len(boxes) < 3:
        return boxes
    areas = sorted(w * h for _, _, w, h in boxes)
    typical_area = median(areas[:max(2, (len(areas) + 1) // 2)])
    result = []
    for x, y, w, h in boxes:
        bounds = (x, y, w, h)
        if h < .85 * w or w * h < 1.33 * typical_area:
            result.append(bounds)
            continue
        center_strip = lightness[y:y + h, x + round(.16 * w):x + round(.84 * w)]
        row_levels = np.median(center_strip, axis=1)
        first, last = max(1, round(.30 * h)), min(h - 1, round(.70 * h))
        if first >= last:
            result.append(bounds)
            continue
        seam = first + int(np.argmin(row_levels[first:last]))
        gap_level = row_levels[seam]
        paper_level = min(np.median(row_levels[:seam]), np.median(row_levels[seam:]))
        middle = center_strip.shape[1] // 2
        if middle == 0 or paper_level - max(
            np.median(center_strip[seam, :middle]), np.median(center_strip[seam, middle:])
        ) < 50:
            result.append(bounds)
            continue
        before, after = seam, seam + 1
        while before > 0 and row_levels[before - 1] < gap_level + 20:
            before -= 1
        while after < h and row_levels[after] < gap_level + 20:
            after += 1
        parts = ((x, y, w, before), (x, y + after, w, h - after))
        if _is_valid_label_split(parts, gray, typical_area) and before >= .28 * h and after <= .72 * h:
            result.extend(parts)
        else:
            result.append(bounds)
    return result


def _is_valid_label_split(parts, gray, typical_area):
    for x, y, w, h in parts:
        if not .56 * typical_area <= w * h <= 1.6 * typical_area:
            return False
        patch = gray[y:y + h, x:x + w]
        if max(_barcode_texture(patch), _barcode_texture(patch.T)) < .43:
            return False
    return True


def _unrotate_box(bounds, inverse, width, height):
    x, y, w, h = bounds
    corners = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]]) @ inverse.T
    left, top = np.maximum(0, np.floor(corners.min(axis=0))).astype(int)
    right, bottom = np.minimum((width, height), np.ceil(corners.max(axis=0))).astype(int)
    if left < right and top < bottom:
        return int(left), int(top), int(right - left), int(bottom - top)
    return None


def _recover_faint_outlines(boxes, candidates, lightness):
    """Keep weaker paper masks only when their edges and surrounding labels agree."""
    if len(boxes) < 4 or not candidates:
        return

    height, width = lightness.shape
    typical_area = median(w * h for _, _, w, h in boxes)
    radius_squared = 1.55 ** 2 * typical_area
    centers = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
    for _, bounds in sorted(candidates, reverse=True):
        x, y, w, h = bounds
        if not (0 < x < x + w < width and 0 < y < y + h < height):
            continue
        if not 0.48 * typical_area <= w * h <= 1.55 * typical_area:
            continue
        if any(_same_label(bounds, old) for old in boxes):
            continue
        if not any((x + w / 2 - cx) ** 2 + (y + h / 2 - cy) ** 2 <= radius_squared for cx, cy in centers):
            continue
        if _bright_paper_sides(bounds, lightness) >= 3:
            boxes.append(bounds)


def _has_paper_boundary(bounds, lightness, yellow, has_color):
    """Reject contours that are no whiter than their immediate surroundings."""
    x, y, w, h = bounds
    height, width = lightness.shape
    margin = max(3, round(min(w, h) * .15))
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(width, x + w + margin), min(height, y + h + margin)
    if sum((x == 0, y == 0, x + w >= width, y + h >= height)) >= 2:
        return False

    ring = np.ones((bottom - top, right - left), dtype=bool)
    ring[y - top:y + h - top, x - left:x + w - left] = False
    if not ring.any():
        return False
    brightness_contrast = float(np.mean(lightness[y:y + h, x:x + w])) - float(
        np.mean(lightness[top:bottom, left:right][ring])
    )
    if not has_color:
        return brightness_contrast >= 6

    background_yellow = float(np.median(yellow[top:bottom, left:right][ring]))
    paper_yellow = float(np.median(yellow[y:y + h, x:x + w]))
    color_contrast = background_yellow - paper_yellow
    return color_contrast >= 3 and (brightness_contrast >= 6 or color_contrast >= 8)


def _recover_label_boxes(boxes, gray, lightness, yellow, has_color):
    """Recheck paper regions with distinct barcode stripes and plausible label dimensions."""
    if len(boxes) < 4:
        return

    typical_area = median(w * h for _, _, w, h in boxes)
    candidates = []
    for settings in ((142, 68, 27, 8), (139, 100, 9, 10), (142, 132, 13, 9)):
        for score, bounds in _label_candidates(gray, lightness, yellow, *settings, recovery=True):
            x, y, w, h = bounds
            area_ratio = w * h / typical_area
            if not 0.44 <= area_ratio <= 1.65 or not 0.45 <= w / h <= 2.5:
                continue
            if any(_same_label(bounds, old) for old in boxes):
                continue
            if area_ratio >= 0.68 and _has_paper_boundary(bounds, lightness, yellow, has_color):
                candidates.append((score, bounds))
                continue

            # Glare and tinted film can hide the color transition on one side.
            # Use the remaining edges only where nearby labels corroborate the shape.
            neighbors = sum(
                abs((x + w / 2) - (ox + ow / 2)) < 1.6 * (w + ow)
                and abs((y + h / 2) - (oy + oh / 2)) < 1.6 * (h + oh)
                for ox, oy, ow, oh in boxes
            )
            if neighbors >= 2 and _bright_paper_sides(bounds, lightness) >= 3:
                candidates.append((score, bounds))

    for _, bounds in sorted(candidates, reverse=True):
        if not any(_same_label(bounds, old) for old in boxes):
            boxes.append(bounds)


def _bright_paper_sides(bounds, lightness):
    x, y, w, h = bounds
    height, width = lightness.shape
    margin = max(3, round(min(w, h) * .15))
    paper_level = float(np.median(lightness[y:y + h, x:x + w]))
    sides = (
        lightness[max(0, y - margin):y, x:x + w],
        lightness[y + h:min(height, y + h + margin), x:x + w],
        lightness[y:y + h, max(0, x - margin):x],
        lightness[y:y + h, x + w:min(width, x + w + margin)],
    )
    return sum(side.size > 0 and paper_level - float(np.median(side)) >= 22 for side in sides)


def _filter_background_boxes(boxes, gray, lightness):
    if not boxes:
        return []

    height, width = gray.shape
    typical_area = median(w * h for _, _, w, h in boxes)
    neighborhood_radius = 2.5 * np.sqrt(typical_area)
    centers = np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes])
    kept = []
    for index, bounds in enumerate(boxes):
        x, y, w, h = bounds
        bright_sides = _bright_paper_sides(bounds, lightness)
        if bright_sides == 0:
            continue
        nearby = np.linalg.norm(centers - centers[index], axis=1) <= neighborhood_radius
        has_neighbor = np.count_nonzero(nearby) > 1
        touches_edge = x == 0 or y == 0 or x + w >= width or y + h >= height
        if touches_edge:
            # The image boundary can masquerade as a paper edge after cropping.
            if not has_neighbor or bright_sides < 3 or w * h < .65 * typical_area:
                continue
        if touches_edge or (not has_neighbor and len(boxes) > 1):
            patch = gray[y:y + h, x:x + w]
            if bright_sides < 3 or max(_barcode_texture(patch), _barcode_texture(patch.T)) < .60:
                continue
        kept.append(bounds)
    return kept


def _label_candidates(gray, lightness, yellow, yellow_limit, lightness_limit, opening, closing=13, *,
                      recovery=False, faint_outline=False):
    height, width = gray.shape
    unit = min(height, width) / 1280
    minimum_occupancy = 0.64 if recovery else 0.55
    minimum_paper = 0.76 if recovery else 0.65
    minimum_texture = 0.43 if recovery else 0.36
    paper_yellow_limit = yellow_limit if recovery else 137
    paper_lightness_limit = lightness_limit if recovery else 80
    if faint_outline:
        minimum_paper = .58
        minimum_texture = .38
        paper_yellow_limit = yellow_limit
        paper_lightness_limit = lightness_limit
    opening_shape = opening if isinstance(opening, tuple) else (opening, opening)
    opening_size = tuple(max(3, round(length * unit)) for length in opening_shape)
    closing_size = max(3, round(closing * unit))
    white = ((yellow < yellow_limit) & (lightness >= lightness_limit)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, opening_size))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((closing_size, closing_size), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        measured_area = w * h if faint_outline else area
        if not 0.002 <= measured_area / (width * height) <= 0.045:
            continue
        occupancy = area / (w * h)
        if not 0.4 <= w / h <= 3.5 or occupancy < minimum_occupancy:
            continue
        if w < 75 * unit and h < 105 * unit:
            continue
        if (x == 0 or x + w == width) and w < 120 * unit:
            continue
        region_yellow = yellow[y:y + h, x:x + w]
        region_lightness = lightness[y:y + h, x:x + w]
        paper = np.mean((region_yellow < paper_yellow_limit) & (region_lightness >= paper_lightness_limit))
        if paper < minimum_paper:
            continue
        patch = gray[y:y + h, x:x + w]
        texture = max(_barcode_texture(patch), _barcode_texture(patch.T))
        if texture >= minimum_texture:
            # Prefer a complete label outline to a small fragment with sharper print.
            extent_score = .30 * np.sqrt(w * h) / (190 * unit)
            yield (occupancy + paper + texture + extent_score, (x, y, w, h))


def _barcode_texture(patch):
    # A barcode has runs of parallel dark-to-light edges across adjacent rows.
    dx = np.abs(cv2.Sobel(patch, cv2.CV_16S, 1, 0))
    dy = np.abs(cv2.Sobel(patch, cv2.CV_16S, 0, 1))
    stripes = ((dx >= 60) & (dx > dy * 2)).astype(np.float32)
    local = cv2.boxFilter(stripes, -1, (max(20, patch.shape[1] // 3), max(8, patch.shape[0] // 7)))
    return float(np.max(local))


def _same_label(first, second, *, overlap=.55):
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    overlap_width = max(0, min(x + w, other_x + other_w) - max(x, other_x))
    overlap_height = max(0, min(y + h, other_y + other_h) - max(y, other_y))
    return overlap_width * overlap_height >= overlap * min(w * h, other_w * other_h)
