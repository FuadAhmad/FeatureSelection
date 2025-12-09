#!/bin/bash

echo "Starting calculation for Table 5 ..."

# parameter -n: number of feature to select, -t: table no.
python3 feature_selection.py -n=5 -t=5 


echo "...Tasks completed!"