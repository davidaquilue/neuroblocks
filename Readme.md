# neuroblocks

Package description
---------------------
This package accumulates functions that serve the typical Whole Brain Modelling 
project on Alzheimer's Disease research.

Folders
------------

### neuroblocks
The `src` directory contains a set of modules that help manage data loading,
path management and computation of results.

These are straightforward, will be further documented as the pipeline grows.

- `bids_utils`: participants tables and file names following the
  [neuroimaging data conventions](docs/neuroimaging_data_conventions.md)
- `data_gathering`: 
- `data_preparation`: 
- `derivatives`: provenance (`dataset_description.json`, `parameters.json`),
  `status.tsv` and renaming helpers for the derivative folders written by the
  preprocessing pipelines
- `feature_extraction`:
- `plotting`:
- `atlasses`: Contains a series of atlases images for different useful parcellations that we will 
use throughout our work
 

### tests
The `studies` folder contains a set of subfolders, each of them containing 
the scripts used to compute and analyze results in different studies.

### Included atlasses

Currently implemented parcellations are the following:
- SchaeferN (N=100, 200, 400, 1000)
- Glasser
- DBS80

Additionally, it includes other types of masks that may be useful for further work 
such as Cortical ROI masks for Centiloid value computation or cerebellar masks for 
PET SUVR computation.


Documentation
--------------
- [Neuroimaging data conventions](docs/neuroimaging_data_conventions.md): the shared
  contract (names, derivative folders, arrays, tables, versioning) of the
  preprocessing pipelines, the dataset releases and the `neuroblocks` code that reads
  their outputs.


Technical details
---------------------------
The code is developed using Python `3.9`.

Matlab API and everything should be accounted for! Same matlab engine as matlab version!

A miniconda virtual environment is used, containing the packages listed in the 
`requirements.txt` file.

*Additional Technical Details such as the use of GPU or other software*
