#!/bin/bash

echo "Starting calculation for Table 2 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=76 -t=2

python3 feature_selection.py -n=60 -t=2

python3 feature_selection.py -n=50 -t=2 

python3 feature_selection.py -n=38 -t=2

python3 feature_selection.py -n=25 -t=2


echo "All tasks of Table 2 completed!"