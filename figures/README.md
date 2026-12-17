# Figure guide

Download [the interactive demo](demo.html) and open it locally. It follows 22 simulated tracks and compares the known bond count with the HMM estimate. These tracks are illustrative. See [the report](../reports/methods.md) for the labeled movie scores.

| Figure | How to read it |
|---|---|
| [From motion to counts](overview.png) | A simulated path, candidate hidden states and the estimated count timeline |
| [State diagram](states.png) | Each transition gains or loses one bond. Reaching zero ends the track. |
| [Model comparison](models.png) | Exact count accuracy on the three labeled movies |
| [Confusion matrix](confusion.png) | Read each true-count row across to see which counts the model selected. |
| [Site comparison](sites.png) | The effect of choosing six or 18 sites in simulations |
| [Kinetics](kinetics.png) | Left: formation and loss against LPS. Right: conditions with the same listed settings. Markers are medians of five movies and lines run from smallest to largest. |

Run `python reports/build.py` from the repository root to recreate the six PNGs and the [illustrated PDF](../reports/tracking.pdf). The [reproduction guide](../REPRODUCE.md) includes the separate command for the demo.
