# Feature Selection

This repository contains the code and resources for the paper "Feature Selection via Class-wise Mean Deviation" authored by Abu Fuad Ahmad, Jiefei Liu, Qixu Gong, Satyajayant Misra, and Jayashree Harikumar, accepted and presented at the IEEE International Conference on Machine Learning and Applications (ICMLA) 2025.
 

## 1. 🚀Environment Setting
To run the code in this codebase, you need to set up one environment.

To create an environment (name : 'feature'):

    conda create -n feature python=3.8.20

 To activate the environment:

    conda activate feature 

A full list of requirements can be found
in `requirements.txt`. To install, 

    pip install -r requirements.txt

## 2. 🔬 Qick Start to Reproducing the Results Shown in the Paper
You can reproduce our findings in using the simple batch scripts.
### 2.1 Reproduce results in our paper:
0. Download the data from here: https://eltnmsu-my.sharepoint.com/:x:/r/personal/hcao_nmsu_edu/Documents/DATA/2025_ICMLA_Fuad_Ahmad_DATA/
then put the datasets in the 'data/' folder. 
1. To get the results of Table 1, run: 
```
    bash table1.sh 
```
Similarly, for other tables results, for example, table 5:
```
    bash table5.sh
``` 
### 2.2 Estimate running time (better configuration might use less running time):
Each table from 1 to 4 take approximately 4 hours.
Table 5 and 6 takes approximately 40 minutes.

## 3. Project Structure
```
├── data/                        # Folder for datasets (contents ignored in .gitignore)
├── feature_selection.py         # Feature selection logic and methods
├── models.py                    # Model definitions and training scripts
├── utils.py                     # General utility functions
├── utils_feature_selection.py   # Utilities specific to feature selection
├── tableX.sh                    # Script to get result of Table X
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Ignore rules for data and other files
```


 




