# Bundled model

`wranet_layers.onnx` is the **1.1.4 checkpoint**, bundled so this addon works out
of the box. It is a graph: ONNX Runtime runs it regardless of the topology that
produced it, so the 2.x panel uses it as a predictor.

Say what it is and what it is not:

| | |
|---|---|
| trained topology | 1.1.4 (max-pool encoder, attention skips; 3.28 M parameters) |
| input | `float32`, 1 channel, **fixed 256 × 256**, values in `[0, 1]` |
| output | **14 channels** of logits → softmax → argmax |
| parity (when it was exported) | 4.1e-06 |
| training | 3 OCTAVE volumes, 57 b-scans, 20 epochs, CPU, 218 s |
| validation | mean class Dice **0.638** (FLU 0.27 is the hard class) |

It is **not** a 2.0.x checkpoint: the 2.0.x backbone (channel+spatial residual
attention, transposed-conv decoder, 1.23 M parameters) must be trained
separately. Until then, this graph gives real layer predictions and therefore
real curves in the 2-D DWT tab and a real colour overlay.

If no `.pt` and no `.onnx` is selected and this file is absent, the panel refuses
to predict instead of running an untrained network.

## Licence

Code GPL-3.0-or-later; **these weights are CC BY-SA 4.0** (OCTAVE-derived).
Redistribution requires citing the dataset (doi:10.5281/zenodo.14580071) and the
paper (doi:10.1167/iovs.66.6.55), and the same licence.
