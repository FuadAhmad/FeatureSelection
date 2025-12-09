#!/bin/bash

echo "Starting calculation for Table 3 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=40 -t=3

python3 feature_selection.py -n=30 -t=3

python3 feature_selection.py -n=20 -t=3

python3 feature_selection.py -n=10 -t=3

python3 feature_selection.py -n=5 -t=3 


echo "...Tasks completed!"