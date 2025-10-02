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
    print("Selecting top features...")
    start_time = time.time()
    top_features = utils_fs.get_selected_features_using_CMD(df, n=args.num_feature)
    end_time = time.time()
    print(f"Execution time: {end_time - start_time:.4f} seconds")

    # save features
    file_name = "data/top_"+str(args.num_feature) +"_features_"+ args.dataset +"_dataset.txt"
    # Open the file in write mode and write each string on a new line
    with open(file_name, "w") as file:
        file.write(f"Execution time: {end_time - start_time:.4f} seconds\n")
        for item in top_features:
            file.write(item + "\n")

    print("Saved top features in "+ file_name)

    # Train test on top features only
    print("Training and testing using K-Fold...")
    top_features.append('label')
    top_df = df[top_features]
    #train_test(top_df, test_size=0.5, batch_size= 512, epochs=10, learning_rate= 0.001)
    utils.train_test_kfold(top_df, n_splits=5, batch_size=512, epochs=args.epochs, learning_rate=0.001)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset',
        help="Dataset to use; either 'CICIDS2017' or 'CICIDS2019'", required=False, type=str)

    parser.add_argument('-n', '--num_feature',
        help="Number of features to select.", required=False, type=int )
    parser.add_argument('-e', '--epochs',
        help="Number of epochs to use for training.", required=False, type=int )
    
    parser.set_defaults(dataset='CICIDS2017')  
    parser.set_defaults(num_feature=40)
    parser.set_defaults(epochs=10)
    args = parser.parse_args()
    main(args)
