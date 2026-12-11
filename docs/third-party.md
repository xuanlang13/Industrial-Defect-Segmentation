# Third-party sources and distribution

KolektorSDD2: images and annotations provided by Kolektor Group d.o.o., distributed by [ViCoS Lab](https://www.vicos.si/resources/kolektorsdd2/) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No dataset material or derived visual panels are included. This repository does not grant commercial rights to the dataset.

The ResNet-18 architecture uses [TorchVision 0.16.0](https://github.com/pytorch/vision/blob/v0.16.0/LICENSE) (BSD-3-Clause). The training workflow initialized the encoder with `ResNet18_Weights.IMAGENET1K_V1`. [TorchVision's weight guidance](https://docs.pytorch.org/vision/0.16/models.html) distinguishes pre-trained weight terms from the library's license. The repository distributes neither those weights nor the fine-tuned checkpoint. Standalone inference does not download pretrained weights.

Other dependencies: [PyTorch](https://github.com/pytorch/pytorch/blob/v2.1.0/LICENSE) (BSD-style), [NumPy](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) (BSD-3-Clause), [OpenCV](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) (Apache-2.0; wheels ship their own notices), and research-only [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/COPYING) (BSD-3-Clause). Install from the upstream package sources; this repository includes no dependency binaries or source copies.

Original project source is published for review. No MIT grant is made pending confirmation of rights in the project code.
