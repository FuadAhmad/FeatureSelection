#!/bin/bash

echo "Starting calculation for Table 1 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=76 -t=1 

python3 feature_selection.py -n=60 -t=1

python3 feature_selection.py -n=50 -t=1 

python3 feature_selection.py -n=38 -t=1

python3 feature_selection.py -n=27 -t=1


echo "All tasks of Table 1 completed!"