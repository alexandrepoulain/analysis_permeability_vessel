# Code for the Analysis of Permeability Tests

## Introduction

This repository contains the Python code used to analyse permeability tests performed in vessel-on-chip models.

The analysis is based on two main inputs:

- *Fluorescence video*: A video showing the spatiotemporal evolution of fluorescence intensity both inside and outside the vessel.
- *Brightfield image*: An image of the vessel used to identify its geometry and generate the masks required for the analysis.

The analysis workflow is described step by step in the Jupyter notebook `notebook_interface.ipynb`.

The additional Python scripts contain the functions required to:

- Generate the different masks used throughout the analysis.
- Process the fluorescence videos.
- Extract and analyse fluorescence intensity profiles.
- Determine vessel diameters.
- Calculate permeability coefficients.

## Outputs

For each experiment, the notebook generates Excel files containing the following results:

- *Fluorescence intensity outside the vessel*: Evolution of fluorescence intensity in the regions surrounding the vessel.
- *Fluorescence intensity inside the vessel*: Mean fluorescence intensity within the vessel over time.
- *Vessel diameter*: Mean vessel diameter calculated for each vertical section.
- *Permeability coefficients*: Permeability values calculated for each vessel section using both the old and the new calculation methods.

These outputs allow the spatiotemporal evolution of fluorescence and the permeability properties of the vessel to be quantified.

## How to Use

The complete analysis workflow is described in the notebook `notebook_interface.ipynb`.

To analyse an experiment:

1. Open notebook_interface.ipynb.
2. Follow the instructions provided in the notebook.
3. Load the required fluorescence video and brightfield image when prompted.
4. Execute the notebook cells sequentially to perform the analysis.
5. Retrieve the resulting Excel files containing the analysis outputs.

*Important:* Please follow the steps in the notebook in the order presented, as some operations depend on the results of previous steps.

## Repository Structure

- `notebook_interface.ipynb`: Main notebook containing the analysis workflow and instructions.
- Python scripts (`.py`): Functions used for mask generation, image processing, and permeability analysis.

