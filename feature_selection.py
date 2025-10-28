import os
import time
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

import torch
import torch.nn as nn

import utils
import models 
import utils_feature_selection as utils_fs


def main(args):
    if args.dataset == 'CICIDS2019':
        data_file = 'data/CICIDS2019_Day1-20-percent_common_features_un_norm.csv'
    else:    
        data_file = "data/CICIDS2017_common_features_un_norm.csv"
    assert os.path.isfile(data_file),  'dataset not found.'

    print(args.dataset, "  dataset, loading...")
    df = pd.read_csv(data_file) 
    print("data.shape: ", df.shape)
    
    # Select Top n Feature
    if args.num_feature == 76:
        top_df = df
    else:
        print("Selecting top "+str(args.num_feature)+" features...")
        top_features = utils_fs.get_selected_features_using_CMD(df, n=args.num_feature)
        top_features.append('label')
        top_df = df[top_features]
    
    # Train test on top features only
    print("Training and testing using K-Fold...")
    #train_test(top_df, test_size=0.5, batch_size= 512, epochs=10, learning_rate= 0.001)
    if args.table in [1, 2]:
        metrics=['accuracy', 'macro avg']
        utils.train_test_kfold_avg(top_df, n_splits=5, batch_size=512, epochs=args.epochs, learning_rate=0.001, metrics=metrics)
    elif args.table in [3, 4]:
        metrics=['macro avg']
        utils.train_test_kfold_avg(top_df, n_splits=5, batch_size=512, epochs=args.epochs, learning_rate=0.001, metrics=metrics)
    elif args.table in [5, 6]:
        metrics=['accuracy', 'macro avg', 'weighted avg']
        utils.train_test_kfold_avg(top_df, n_splits=5, batch_size=512, epochs=args.epochs, learning_rate=0.001, metrics=metrics)
    else:
        utils.train_test_kfold(top_df, n_splits=5, batch_size=512, epochs=args.epochs, learning_rate=0.001)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset',
        help="Dataset to use; either 'CICIDS2017' or 'CICIDS2019'", required=False, type=str)

    parser.add_argument('-n', '--num_feature',
        help="Number of features to select.", required=False, type=int )
    parser.add_argument('-e', '--epochs',
        help="Number of epochs to use for training.", required=False, type=int)
    parser.add_argument('-t', '--table',
        help="Table number from the paper.", required=False, type=int)
    #parser.add_argument('--m-mean', dest='mean', help='Run script for each table output')
    
    parser.set_defaults(dataset='CICIDS2017')  
    parser.set_defaults(num_feature=40)
    parser.set_defaults(epochs=10)
    parser.set_defaults(table=0) #parser.set_defaults(mean=False)
    args = parser.parse_args()

    # Set default dataset based on table number 
    if args.table in [1, 3, 5]:  # table to dataset mapping
        args.dataset = 'CICIDS2017'
    elif args.table in [2, 4, 6]:
        args.dataset = 'CICIDS2019'

    main(args)

