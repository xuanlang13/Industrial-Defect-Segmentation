# View an actual detection example locally

After obtaining the frozen checkpoint and downloading KolektorSDD2 from ViCoS, run:

```sh
python run_detector.py --input KolektorSDD2/test/20042.png --output outputs/example --deep-audit
python -m examples.compare --image KolektorSDD2/test/20042.png --gt KolektorSDD2/test/20042_GT.png --mask outputs/example/masks/20042.png.png --overlay outputs/example/overlays/20042.png.png --output outputs/comparison.png
```

The comparison uses the real input, original annotation and actual saved prediction. If the output folder already exists, use the new run path printed by the CLI. Case 20042 was a true positive in the frozen evaluation (model-grid Dice 0.8665). The image and generated panels are kept local; the dataset is under CC BY-NC-SA 4.0.
