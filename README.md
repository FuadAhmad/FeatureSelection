# Feature Selection

This repository contains the code for the paper "Feature Selection via Class-wise Mean Deviation" (Ahmad et al., 2025) accepted in ICMLA 2025.
 

## Requirements & Setup
To install, 
You can run the following command:
to clone the repository into a folder of your choice:

    git clone https://github.com/FuadAhmad/FeatureSelection.git

To create an environment (name : 'feature'):

    conda create -n feature python=3.8.20

 To activate the environment:

    conda activate feature 

A full list of requirements can be found
in `requirements.txt`. To install, 

    pip install -r requirements.txt

 
## Runnig the Code

Put the datasets in 'data/' folder. 
Instructions for running the code are below.

By default the training parameters are 
dataset: CICIDS2017, num_feature: 40, epoch: 10.

To run on default settings, 

    python3 feature_selection.py 

To change the parameters, For example to train on CICIDS2019 dataset and 100 epochs, run 

    python3 feature_selection.py -d=CICIDS2019 -e=100

Selected top feature names will be saved in a text file in the data/ folder. 




