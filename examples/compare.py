"""Compose a local four-panel comparison from real inputs and CLI outputs."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from detector.vision import read_bgr, write_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('image', 'gt', 'mask', 'overlay', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    panels = [read_bgr(p) for p in (args.image, args.gt, args.mask, args.overlay)]
    if len({p.shape for p in panels}) != 1:
        raise ValueError('All panels must have the original image dimensions')
    headers = []
    for name, panel in zip(('Input', 'Ground truth', 'Predicted mask', 'Overlay'), panels):
        header = np.full((32, panel.shape[1], 3), 255, dtype=np.uint8)
        cv2.putText(header, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        headers.append(np.vstack((header, panel)))
    write_png(args.output, np.hstack(headers))


if __name__ == '__main__':
    main()
