# Scene images used in E7

The eight files `my_01_building.jpg` … `my_08_free.jpg` were supplied by the student under the
file names of the scene list in the assignment (building, portrait, large flat area, repetitive
pattern, saturated red/blue, low light, foliage, free choice).

**They are not camera photographs.** Each file shows the four-pointed sparkle watermark of an AI
image generator near its bottom-right corner, has a resolution of exactly 3200 × 2400 (or
2400 × 3200) and contains no camera (EXIF) metadata. They are therefore used — and described in
the report — only as colour sources for synthetic plates with a known ground truth, in the same
way as the colour references in `../reference_colour/`. They are not presented as the student's
own photographs, and the "own photographs" item of the assignment is reported as not met.

Properties relevant to the experiment:

* JPEG with 4:4:4 chroma sampling (no shared luma component between the channels, unlike the
  4:2:0 references in `../reference_colour/`);
* the images were not composed from separate exposures, so their channels have no inherent
  misregistration and the ground truth of a synthetic plate is exact;
* the watermark lies about 165 px (5–7 %) from the right and bottom borders, i.e. inside the
  10 % margin that is ignored when the alignment score is computed.

To repeat E7 with real photographs, replace the files with camera images of the same names and
run `python run_all.py --only e7`.
