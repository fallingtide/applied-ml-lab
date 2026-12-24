# Finding ships in 80 × 80 satellite tiles

The selected CNN uses three convolution and pooling blocks, eight filters per layer and 3 × 3 kernels. It has **2,193 trainable parameters**. The original experiment used 3,200 training images, 400 validation images and 400 test images.

| Held-out tiles | Predicted background | Predicted ship |
| --- | ---: | ---: |
| Background | 309 | 4 |
| Ship | 1 | 86 |

The model identified 86 of 87 ships and raised four false alarms. Accuracy was **395/400 (98.75%)**, with a 95% Wilson interval of 97.11% to 99.46%. This estimate describes a random tile split. Transfer to new ports or acquisition dates remains untested.

[Saved metrics](metrics.json) · [Experiment code](cnn_work.py) · [Linear baseline](linear_baseline.py)

Run `python verify.py` without images to check parameter counts, receptive fields, translations and early stopping. For training, supply the original 4,000-image `shipsnet.json` here. The loader expects flattened channel-first RGB pixels under `data` and binary `labels`. Run `python linear_baseline.py` for pooling and cropping comparisons or `python cnn_work.py` for the dense and convolutional validation runs. The latter keeps the test set separate. The recorded test evaluation is from the original study.
