"""Check frozen checkpoint, version compatibility, and a small forward pass."""
from pathlib import Path
import json
import sys

from detector.config import DEFAULT_CHECKPOINT, EXPECTED_SHA256, FROZEN_THRESHOLD
from detector.model import load_frozen_model


def main() -> int:
    try:
        import numpy
        import cv2
        import torch
        import torchvision
        print('Python:', sys.version.split()[0])
        print('torch:', torch.__version__, '| torchvision:', torchvision.__version__)
        print('numpy:', numpy.__version__, '| opencv:', cv2.__version__)
        print('CUDA available:', torch.cuda.is_available())
        model, checkpoint, actual = load_frozen_model(DEFAULT_CHECKPOINT, torch.device('cpu'))
        print('Checkpoint SHA256:', actual)
        print('Threshold:', FROZEN_THRESHOLD)
        print('Checkpoint epoch:', checkpoint.get('epoch'))
        # Checking the loaded architecture requires no real data or GPU.
        with torch.inference_mode():
            y = model(torch.zeros(1, 3, 64, 64))
        assert tuple(y.shape) == (1, 1, 64, 64)
        print('PASS: independent package, checkpoint and model forward')
        return 0
    except Exception as exc:
        print('FAIL:', type(exc).__name__ + ':', exc, file=sys.stderr)
        print('Expected checkpoint at:', DEFAULT_CHECKPOINT, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
