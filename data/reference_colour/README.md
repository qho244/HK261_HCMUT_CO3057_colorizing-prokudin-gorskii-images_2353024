# Colour references used for the synthetic experiments (E1-E5, E7, E8)

These 13 colour images are **not** original photographs taken for this project, and they
are not results of this project. They are colour composites of Prokudin-Gorskii plates
from the Library of Congress (public domain) as aligned and published in a public
CS194-26 student repository ("Colorizing the Prokudin-Gorskii Collection").

They are used only as colour sources: each one is split into B, G, R, shifted by known
amounts and degraded (see `src/synth.py`) to build synthetic plates with ground truth.

Checks done before use:
- residual misregistration between channels was measured with gradient ZNCC (search
  +-4 px at half resolution, 15 % border ignored): 0 px for all 13 images kept;
- `train_color.jpg` from the same repository was **excluded** because its R channel is
  ~4 px off;
- a finer, seed-independent residual of 1-2 px is still visible at full resolution
  (see `results/tables/e1_source_bias.csv` and Section 5.2 of the report).

Credit: Prokudin-Gorskiĭ photograph collection, Library of Congress, Prints and
Photographs Division; colour alignment by the author of the CS194-26 repository.
