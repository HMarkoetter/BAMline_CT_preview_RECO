# BAMline CT Reconstruction Workflows

This README describes two BAMline computed tomography (CT) acquisition and reconstruction workflows:

1. **Interlaced step-scan CT:** preview reconstruction during acquisition, followed by optional movement correction and full-volume reconstruction.
2. **Continuous on-the-fly CT:** reconstruction after acquisition from an HDF5 dataset, with interactive parameter tuning and blockwise volume reconstruction. Two programs exist for this: the current **HDF5 panel** (`on_the_fly_CT_hdf5_panel.py`) and the older `on_the_fly_CT_GPT_parallel.py`.

The workflows share TomoPy-based reconstruction but use different acquisition formats and angle handling. They are **not interchangeable without adapting the input data and metadata**.

## 1. Software overview

|Workflow|Entry point|Main reconstruction implementation|Input|
|-|-|-|-|
|Interlaced step-scan CT|`BAMline_step_scan_CT-reco/BAMline_CT_Start.py`|`BAMline_step_scan_CT-reco/interlaced_CT_16_bit_integer_movement_correction.py`|Sequential projection image files plus scan metadata text files|
|Continuous on-the-fly CT (current)|`BAMline_on_the_fly_CT-reco/on_the_fly_CT_hdf5_panel.py`|Same script|HDF5 dataset with projections and instrument metadata|
|Continuous on-the-fly CT (older)|`BAMline_on_the_fly_CT-reco/on_the_fly_CT_GPT_parallel.py`|Same script|HDF5 dataset with projections and instrument metadata|

### Common dependencies

Both workflows use Python, NumPy, PyQt5, TomoPy and Pillow. The step-scan workflow also uses SciPy, `qimage2ndarray` and custom helper modules. The on-the-fly programs also use `h5py`, SciPy, OpenCV (`cv2`), `pvaccess`/`pvapy` and `algotom`; `on_the_fly_CT_GPT_parallel.py` additionally imports `joblib`. ASTRA with CUDA support is required **only** if the `FBP_CUDA` reconstruction option is selected.

Install compatible versions of the dependencies in the BAMline reconstruction environment (in use: conda environment with Python 3.7 and TomoPy 1.15). Exact versions are not pinned in the repository.

## 2. Interlaced step-scan CT: reconstruction during acquisition

### Purpose

The step-scan workflow monitors a scan as individual projection images appear on disk. It produces periodic preview slices from the projections acquired so far. Once acquisition ends, it can optionally perform movement correction and reconstruct the full volume.

### Program flow

1. Run `BAMline_CT_Start.py` and select an image from the scan.
2. The launcher reads `parameter.csv` and opens the configuration interface provided by `ask_once`.
3. Select the `interlaced_CT_preview_reco_movement_correction` mode to load `CT_preview` from `interlaced_CT_16_bit_integer_movement_correction.py`.
4. If requested, helper tools determine the center of rotation (COR) and pixel size.
5. The launcher passes settings and paths to `CT_preview`; click **Start** in the preview window to begin processing.
6. The reconstruction module watches for incoming image files, performs normalization and geometric corrections, and generates preview reconstructions.
7. At the end of the scan, optional movement correction, ring filtering, phase retrieval and full-volume reconstruction can be performed.

### Required inputs

The reconstruction module expects the scan directory to contain:

* Sequentially numbered projection and flat-field image files, using the filename pattern inferred from the initially selected image.
* `parameter.csv`, containing parameters such as `box_lateral_shift`, `number_of_sequences`, `sequence_size`, `FF_sequence_size`, and `zero_deg_proj`.
* `theta_list.txt`: projection angles in degrees, in acquisition order.
* `X_offset_list.txt`: lateral offsets used for projection alignment.
* `theta_first_list.txt`: metadata used to reorder interlaced sequences and apply movement corrections.

The workflow also expects special reference images at defined positions in the image sequence, including initial 0°, 90° and 180° images and flat fields. The file ordering must match the acquisition scheme assumed by the code.

### Processing features

* Dark-field and flat-field normalization.
* Projection padding for an extended field of view.
* Optional detector tilt correction and subpixel shifts from the offset list.
* Periodic reconstruction of a small set of slices using the available projection angles.
* Optional Paganin-style phase retrieval via `tomopy.prep.phase.retrieve_phase`.
* Optional movement correction through the custom `movement_correction_callable.Movement_corrector` component.
* Optional advanced ring filtering before full-volume reconstruction.
* Blockwise full-volume reconstruction with TomoPy or ASTRA/CUDA.
* Optional saving of normalized projections and preview images.

### Output

The output directory contains subdirectories named `Prev`, `Vol`, `Changes`, and optionally `Norm`. The script also writes `reconstruction_protocol.txt`. Output image formats follow the selected source image extension, subject to Pillow support.

### Important implementation notes

* The launcher supports other modes, but this README specifically covers the **movement-correction** implementation.
* The reconstruction loop waits for files to appear on disk. A visible filename does not necessarily mean writing has completed; production deployments should validate file readiness.
* Preview updates use the user-configured `preview_frequency` control; the program initially sets it to approximately half the sequence size.
* The full-volume reconstruction is conditional on the corresponding GUI checkbox.
* The optional movement-correction step requires `movement_correction_callable.py`, which is not described here in detail.

## 3. Continuous on-the-fly CT: reconstruction after acquisition

Both programs read an acquired HDF5 scan, allow interactive tuning of reconstruction parameters on a test slice, and reconstruct the selected volume in memory-manageable blocks. This is **post-acquisition** reconstruction, despite the name "on-the-fly": newly arriving projections are not reconstructed during the scan.

### Program flow

1. Run the program (`on_the_fly_CT_hdf5_panel.py` or `on_the_fly_CT_GPT_parallel.py`).
2. Load the completed HDF5 scan: click **Load**, or (HDF5 panel only) drag and drop the `.h5` file onto the window.
3. The program reads the projection volume, rotation-angle metadata, and available pixel-size, energy and distance metadata.
4. It loads a selected detector row, normalizes it, and builds a sinogram for test reconstruction.
5. Adjust COR, COR roll, angle offset, ring/stripe filtering, phase retrieval, algorithm and filter. Reconstruct test slices as needed.
6. Select the slice range, cropping, output format and destination.
7. Click **Reconstruct Volume** to process the volume block by block.

### Expected HDF5 structure

|Dataset path|Purpose|
|-|-|
|`/entry/data/data`|Projection image stack; flat fields are the first frames (and optionally also the last frames)|
|`/entry/instrument/NDAttributes/<rotation axis>`|Rotation-angle metadata (see below)|
|`/entry/instrument/NDAttributes/CT_Pixelsize`|Pixel size in µm, if present|
|`/entry/instrument/NDAttributes/DMM_Energy`|Energy in keV, if present|
|`/entry/instrument/NDAttributes/CT-Kamera-Z`|Camera position; the propagation distance is prefilled as (`CT-Kamera-Z` + 25) / 10 cm|

Rotation axis:

* **HDF5 panel:** tries `CT_MICOS_W`, `AEROTECH_W`, `SAMPLE_MICOS_W1`, `SAMPLE_MICOS_W2`, `SAMPLE_HUBER_W`, `SAMPLE_W` and `SAMPLE_MICOS_piezos`, uses the first one that contains a forward 180°/360° scan, and lists the valid ones in a drop-down.
* **GPT_parallel:** hard-coded to `SAMPLE_MICOS_piezos`; the alternatives are present as comments in the script and must be swapped in by hand if a different rotation stage was used.

### Processing features (both programs)

* Flat-field normalization with configurable dark-field and back-illumination offsets; flat fields before only, or before and after the scan.
* Optional ring correction using a median-filtered projection mean (ring radius).
* Optional algotom `remove_all_stripe` stripe removal on every sinogram (snr, la_size, sm_size; default 3 / 51 / 21), run in parallel with a process pool.
* Optional Paganin phase retrieval (`tomopy.prep.phase.retrieve_phase`), applied to the flat-corrected transmission **before** −log. Each volume block is filtered with a 32-row margin above and below and cropped again, so block joins show no seams. The test slice is filtered the same way (±32 rows) and matches the corresponding volume slice.
* Estimation of the angular step from the recorded angles.
* Test reconstruction across a batch of candidate COR values, with cached slices for faster inspection.
* 180° centered and 360° off-axis reconstruction configurations.
* TomoPy reconstruction or ASTRA/CUDA `FBP_CUDA`.
* Circular masking, cropping and output scaling (32-bit float or 16-bit integer with a chosen grey-value window).
* Blockwise full-volume reconstruction (HDF5 panel: **64 detector rows** per block); the last block stops at the selected last slice.
* TIFF or HDF5 volume output.
* Publication of preview images through EPICS PVAccess (HDF5 panel: channel `BAMline:CTReco_I`), intended for an ImageJ EPICS AreaDetector viewer.

### Differences in `on_the_fly_CT_GPT_parallel.py`

Phase retrieval, stripe removal, flat-field handling, last-block clipping, HDF5 data type and UI loading work as in the HDF5 panel. Remaining differences:

* Blocks of **256 detector rows**; PVAccess channel `BAMline:CTReco_H`.
* The test reconstruction computes a batch of 127 CORs around the set value and displays cached slices while the COR stays inside that batch; changing any other reconstruction setting recomputes the batch.
* Rotation start: the last still projection is found as the last angle that rounds below 1°, plus 3 frames; the HDF5 panel uses the first moving frame plus 2. The two programs can therefore start the angle list a few projections apart (7 projections, about 0.5°, on a 0.072°/frame scan), so their slices are slightly rotated against each other.
* TIFF slice numbers start at `0000` for the first reconstructed slice (HDF5 panel: `0001`).
* Sets the NumExpr thread environment variables to 128; tune thread settings to the actual workstation.

### Output

The program writes a reconstruction-parameter CSV file (`<scan>_parameter.csv`) and the reconstructed volume. TIFF slices go to `<chosen folder>/<parent folder of the scan>/<scan>_reco/`; an HDF5 volume is written as `<chosen folder>/<parent folder of the scan>/<scan>_reco.h5`. The HDF5 output uses a dataset named `Volume` (same data type as the slices, `uint16` or `float32`) and copies `/entry/instrument/NDAttributes` and `/entry/instrument/performance` from the input file.

### Important implementation notes

* The code estimates a constant angular increment from the recorded angles and constructs an evenly spaced angle list. This approximation should be checked for scans with acceleration, irregular triggering or dropped frames.
* Flat fields are assumed at the start of the image stack (and optionally at the end).
* Phase retrieval and stripe removal on full volumes need a lot of RAM: a 2160-row, 2500-projection scan peaked at about 48 GB with the HDF5 panel (64-row blocks); GPT_parallel's 256-row blocks need more.

## 4. Choosing a workflow

|Requirement|Recommended workflow|
|-|-|
|Check reconstruction quality while an interlaced step scan is running|Step-scan preview|
|Monitor the effects of additional step-scan projections|Step-scan preview|
|Apply sequence-aware movement correction to an interlaced scan|Step-scan workflow|
|Reconstruct a completed continuous-rotation HDF5 scan|On-the-fly, HDF5 panel|
|Interactively compare many candidate rotation centers|On-the-fly, HDF5 panel|
|Export a reconstructed HDF5 volume|On-the-fly, HDF5 panel|

## 5. Validation checklist

Before using a reconstruction for quantitative analysis, verify:

1. **Angle mapping:** number and ordering of projection images match the angle metadata.
2. **References:** flat fields and dark-field offsets are valid and correctly associated with the projections.
3. **Rotation geometry:** COR, detector tilt, angular offset, and 180°/360° scan type are correct.
4. **Pixel size and units:** physical pixel size, energy, and propagation distance use the units expected by TomoPy.
5. **Data integrity:** no incomplete files, missing frames, zero normalization denominators or invalid values.
6. **Reconstruction output:** image orientation, crop dimensions, dynamic range, and numerical data type are correct.
7. **Reproducibility:** preserve acquisition metadata, reconstruction parameters, software versions and any movement-correction results.

## 6. Related source files

**Step-scan** (`BAMline_step_scan_CT-reco/`):

* `BAMline_CT_Start.py`
* `interlaced_CT_16_bit_integer_movement_correction.py`
* `ask_once.py`, `find_COR.py`, `find_pixel_size.py`, `movement_correction_callable.py` (supporting modules)
* Associated Qt UI files, including `CT-preview.ui`

**On-the-fly** (`BAMline_on_the_fly_CT-reco/`):

* `on_the_fly_CT_hdf5_panel.py` (current)
* `on_the_fly_CT_GPT_parallel.py` (older)
* `on_the_fly_CT_reco_hdf_dock_widget.ui` (used by both)

This README reflects the Python source code in this repository. It describes intended workflows and observed implementation behavior, not a verified end-to-end installation or benchmark.
