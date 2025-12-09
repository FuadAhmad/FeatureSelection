#!/bin/bash

echo "Starting calculation for Table 4 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=40 -t=4

python3 feature_selection.py -n=30 -t=4

python3 feature_selection.py -n=20 -t=4

python3 feature_selection.py -n=10 -t=4

python3 feature_selection.py -n=5 -t=4


echo "...Tasks completed!"