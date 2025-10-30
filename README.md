# Feature Selection

This repository contains the code and resources for the paper "Feature Selection via Class-wise Mean Deviation" authored by Abu Fuad Ahmad, Jiefei Liu, Qixu Gong, Satyajayant Misra, and Jayashree Harikumar, accepted at the IEEE International Conference on Machine Learning and Applications (ICMLA) 2025, to be presented from December 3–5.
 

## Requirements & Setup
To install, 
You can run the following command:

To create an environment (name : 'feature'):

    conda create -n feature python=3.8.20

 To activate the environment:

    conda activate feature 

A full list of requirements can be found
in `requirements.txt`. To install, 

    pip install -r requirements.txt


## Repository Structure
```
├── data/                        # Folder for datasets (contents ignored in .gitignore)
├── feature_selection.py         # Feature selection logic and methods
├── models.py                    # Model definitions and training scripts
├── utils.py                     # General utility functions
├── utils_feature_selection.py   # Utilities specific to feature selection
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Ignore rules for data and other files
```

## Runnig the Code

Put the datasets in 'data/' folder. 
Instructions for running the code are below.

To get the results of table 1, run: 

    bash table1.sh 

Similiarly, for other tables results, for example table 5:

    bash table5.sh 
 




