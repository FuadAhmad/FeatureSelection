#!/bin/bash

echo "Starting calculation for Table 6 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=5 -t=6 


echo "...Tasks completed!"