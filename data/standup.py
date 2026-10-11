"""Recover the temperature scale of each STANDUP thermal image.

    python -m data.standup    # writes $RESEARCH_DATA_ROOT/datasets/standup/derived/standup_scale.csv

FLIR ONE Pro exports in STANDUP are 8-bit grayscale with automatic ranging: the
scale maximum is printed in the top-right corner and the minimum in the
bottom-right corner (diabetic images, 480x640 portrait). Gray level g maps to
t_min + g / 255 * (t_max - t_min) only after both printed values are known.

Two independent readers read each label: an OCR model, and nearest-template
matching of the fixed font with templates bootstrapped from the OCR reads that
parse cleanly. A value is accepted when both readers agree. Every image where
they disagree was read by eye and is listed in records/standup_scale_visual_reads.csv,
which takes precedence.
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

LABEL_BOXES = {'t_max_c': (360, 0, 480, 40), 't_min_c': (360, 600, 480, 640)}
INK_LEVEL = 150
MIN_DIGIT_HEIGHT = 8  # px; the comma and the degree sign are shorter
TEMPLATE_SIZE = (12, 18)
STANDUP = Path(os.environ['RESEARCH_DATA_ROOT']) / 'datasets/standup'
REPO = Path(__file__).resolve().parents[1]
OCR_VALUE = re.compile(r'(\d{1,2})[,.](\d)')


def label_gray(path, key):
    return np.asarray(Image.open(path).convert('L').crop(LABEL_BOXES[key]), dtype=float)


def digit_glyphs(gray):
    """Ink masks of the digits, left to right; the trailing 'C' is dropped."""
    ink = gray > INK_LEVEL
    columns = np.append(ink.any(0), False)
    glyphs, start = [], None
    for x, on in enumerate(columns):
        if on and start is None:
            start = x
        if not on and start is not None:
            rows = np.where(ink[:, start:x].any(1))[0]
            if rows.max() - rows.min() >= MIN_DIGIT_HEIGHT:
                glyphs.append(ink[rows.min():rows.max() + 1, start:x])
            start = None
    return glyphs[:-1]


def normalized(glyph):
    image = Image.fromarray(glyph.astype(np.uint8) * 255).resize(TEMPLATE_SIZE, Image.BILINEAR)
    return np.asarray(image, dtype=float) / 255


def ocr_read(ocr, gray):
    upscaled = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((360, 120), Image.BICUBIC))
    result, _ = ocr(np.stack([upscaled] * 3, -1))
    text = ' '.join(line[1] for line in result) if result else ''
    match = OCR_VALUE.search(text)
    return text, (float(f'{match.group(1)}.{match.group(2)}') if match else None)


def template_read(templates, gray):
    digits = ''
    for glyph in digit_glyphs(gray):
        v = normalized(glyph)
        digits += min(templates, key=lambda d: np.abs(v - templates[d]).mean())
    return float(digits[:-1] + '.' + digits[-1])


def read_scales(dataset_root, visual_reads_path):
    paths = sorted(Path(dataset_root).glob('diabetic/R*/thermal/*.png'))
    ocr = RapidOCR()

    ocr_reads = {}
    bank = {str(d): [] for d in range(10)}
    for path in paths:
        for key in LABEL_BOXES:
            gray = label_gray(path, key)
            text, value = ocr_read(ocr, gray)
            ocr_reads[path, key] = (text, value)
            if value is not None:
                digits = f'{value:.1f}'.replace('.', '')
                glyphs = digit_glyphs(gray)
                if len(glyphs) == len(digits):
                    for d, glyph in zip(digits, glyphs):
                        bank[d].append(normalized(glyph))
    templates = {d: np.mean(v, 0) for d, v in bank.items()}

    visual = pd.read_csv(visual_reads_path).set_index('file')
    rows = []
    for path in paths:
        file = str(path.relative_to(dataset_root))
        row = {'file': file}
        texts = ''
        for key in LABEL_BOXES:
            text, ocr_value = ocr_reads[path, key]
            texts += text
            row[key] = ocr_value if ocr_value == template_read(templates, label_gray(path, key)) else None
        row['source'] = 'agree'
        if file in visual.index:
            row['t_max_c'], row['t_min_c'] = visual.loc[file, ['t_max_c', 't_min_c']]
            row['source'] = 'visual'
        row['decimal_mark'] = 'comma' if ',' in texts else 'period'
        row['exclude'] = bool(visual.loc[file, 'exclude']) if file in visual.index else False
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', default=STANDUP / 'extracted/STANDUP_Database')
    parser.add_argument('--visual-reads', default=REPO / 'records/standup_scale_visual_reads.csv')
    parser.add_argument('--out', default=STANDUP / 'derived/standup_scale.csv')
    args = parser.parse_args()
    scales = read_scales(args.dataset_root, args.visual_reads)
    unresolved = scales[scales.t_max_c.isna() | scales.t_min_c.isna()]
    print(f'{len(scales)} images, {(scales.source == "visual").sum()} read by eye, {len(unresolved)} unresolved')
    print(unresolved.file.tolist())
    scales.to_csv(args.out, index=False)
