<h1 align="center"> Feature Selection via Class-wise Mean Deviation </h1>

<h3 align="center">
Contributers: Abu Fuad Ahmad, Jiefei Liu, Qixu Gong, Satyajayant Misra, and Jayashree Harikumar
</h3>

<h3 align="center">
Accepted and presented at IEEE International Conference on Machine Learning and Applications (ICMLA) 2025.
</h3>

<h4 align="center">
[Link to Paper - https://ieeexplore.ieee.org/document/11471352]
</h4>

---

## 1. 🚀Environment Setting
To run the code in this codebase, you need to set up one conda environment.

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
2.  Other tables results, for example, table 5:
```
    bash table5.sh
``` 
### 2.2 Estimate running time (better configuration might use less running time):
- Bashes from table1.sh to table4.sh take approximately 4 hours each.
- Bashes table5.sh and table6.sh takes approximately 40 minutes each.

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

## 4. How to Cite

If you use this work, please cite our paper:

```
@INPROCEEDINGS{Ahmad2025ICMLA,
  author={Ahmad, Abu Fuad and Liu, Jiefei and Gong, Qixu and Misra, Satyajayant and Harikumar, Jayashree},
  booktitle={2025 International Conference on Machine Learning and Applications (ICMLA)}, 
  title={Feature Selection via Class-wise Mean Deviation}, 
  year={2025},
  volume={},
  number={},
  pages={698-703},
  keywords={Filtering;Filters;Central Processing Unit;Circuits and systems;Denial-of-service attack;Protocols;Distributed denial-of-service attack;Communication systems;Internet;Computer networks;Feature Selection;Filter Methods;Dimensionality Reduction},
  doi={10.1109/ICMLA66185.2025.00100}}
```
 




