

import os
import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import classification_report, f1_score, confusion_matrix, ConfusionMatrixDisplay
#import tensorflow as tf

from tqdm import tqdm 
from sklearn.model_selection import StratifiedKFold

import models


# Class to load custom dataset
class CustomDataset(Dataset):

    def __init__(self, X_data, y_data, for_binary = False):
        self.X = torch.tensor(X_data, dtype=torch.float32)
        if for_binary:
            self.y = torch.tensor(y_data, dtype=torch.float32)    # Binary classification
        else:
            self.y = torch.tensor(y_data, dtype=torch.long)         # Muti class classification
        self.length = self.X.shape[0]

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    def __len__(self):
        return self.length

def get_dataloaders(train_df, test_df, batch_size = 128):
    #X_train_ft, y_train_ft)
    y_train_ft = train_df['label']
    X_train_ft = train_df.drop(columns=['label'])
    
    # process TEST data #X_test_ft, y_test_ft)
    y_test_ft = test_df['label'] 
    X_test_ft = test_df.drop(columns=['label'])

    #y_test = get_binary_labels(y_test)
    CLASS_LABELS = np.unique(y_train_ft) #LE.inverse_transform(y)#d.unique() 
    print(CLASS_LABELS)
    num_classes = len(CLASS_LABELS)

    #encode labels to numbers
    LE = LabelEncoder()
    LE.fit(y_train_ft)
    y_train_ft = LE.transform(y_train_ft)
    y_test_ft = LE.transform(y_test_ft)

    # Sclae independently or on train?
    testscaler = MinMaxScaler()
    X_train_ft = testscaler.fit_transform(X_train_ft)
    X_test_ft = testscaler.transform(X_test_ft)

    if num_classes == 2:
        train_data_ft = CustomDataset(X_train_ft, y_train_ft, for_binary=True)
        test_data_ft = CustomDataset(X_test_ft, y_test_ft, for_binary=True)
    else:
        test_data_ft = CustomDataset(X_test_ft, y_test_ft)
        train_data_ft = CustomDataset(X_train_ft, y_train_ft)

    train_loader = DataLoader(train_data_ft, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data_ft, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

def get_all_labels_all_preds(model, test_loader, DEVICE = "cpu"):
    model.to(DEVICE)
    model.eval()  # Set the model to evaluation mode
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            # Move the input data and labels to the device
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_labels, all_preds

def train_torch_model(model, num_epochs, train_loader, criterion, optimizer, DEVICE = "cpu", logoutput=True):
    model.to(DEVICE).train()
    for epoch in range(num_epochs): # num_epochs = 10  # Example
        epoch_loss = 0
        for i, (inputs, labels) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch"):
        #for i, (inputs, labels) in enumerate(train_loader): # Assuming you have a DataLoader
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels) # Labels should be LongTensor for CrossEntropyLoss

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        #if (i+1) % 1000 == 0: # Print every 100 steps
        #    print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(epoch+1, num_epochs, i+1, len(train_loader), loss.item()))
        if logoutput:
            print(f"Epoch {epoch+1} Loss: {epoch_loss / len(train_loader)}")
    return model

def test_torch_model(model, test_loader, DEVICE = "cpu"):
    model.to(DEVICE)
    model.eval()  # Set the model to evaluation mode
    all_preds = []
    all_labels = []

    total = 0
    correct = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            # Move the input data and labels to the device
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            # Perform the forward pass
            outputs = model(inputs)

            # Calculate loss or evaluate performance metrics
            #loss = loss_fn(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # Print the results
    #print('Accuracy on the test data: %d %%' % (100 * correct / total))
    report = classification_report(all_labels, all_preds, digits=4)
    print(report)


def get_combined_df(directory):
    df_comb = pd.DataFrame()
    for root, dirs, files in os.walk(directory):
        print(f"Directory: {root}")
        #for dir_name in dirs:
        #    print(f"  Folder: {dir_name}")
        for file_name in files:
            if file_name.endswith('.csv'):
                file_path = os.path.join(root, file_name) #f"  File: {root}/{file_name}"
                print(file_path)
                df = pd.read_csv(file_path)
                print(df.shape) 
                df_comb = pd.concat([df_comb, df])
                #break
    return df_comb

# Cross Validation
def train_test_kfold(df, n_splits=5, batch_size=512, epochs=10, learning_rate=0.001, n=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", DEVICE)

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, df.label)):
        print(f"\nFold {fold + 1}/{n_splits}")
        train_data = df.iloc[train_idx]
        test_data = df.iloc[test_idx]

        #print("train_data.shape:", train_data.shape)
        #print(train_data.label.value_counts())

        num_classes = len(train_data.label.value_counts())
        #print('Number of classes:', num_classes)

        train_loader, test_loader = get_dataloaders(train_data, test_data, batch_size=batch_size)

        model = models.MLP_Mult(input_shape=train_data.shape[1] - 1, num_classes=num_classes).to(DEVICE).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.CrossEntropyLoss()

        model = train_torch_model(
            model=model,
            num_epochs=epochs,
            train_loader=train_loader,
            criterion=loss_fn,
            optimizer=optimizer,
            DEVICE=DEVICE
        )

        test_torch_model(model, test_loader, DEVICE=DEVICE)

def train_test_kfold_avg(df, n_splits=5, batch_size=512, epochs=10, learning_rate=0.001, metrics=['accuracy', 'micro avg', 'weighted avg']):
    """
    Evaluates specified metrics using K-Fold cross-validation.

    Parameters:
    - df: dataset to train and test on.
    - metrics: list of metric names to extract from classification_report
    - n_splits: number of folds for cross-validation

    Returns:
    - Dictionary with mean and std for each requested metric
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", DEVICE)

    results = {metric: [] for metric in metrics}
    for fold, (train_idx, test_idx) in enumerate(skf.split(df, df.label)):
        print(f"\nFold {fold + 1}/{n_splits}")
        train_data = df.iloc[train_idx]
        test_data = df.iloc[test_idx]

        print("train_data.shape:", train_data.shape)
        #print(train_data.label.value_counts())

        num_classes = len(train_data.label.value_counts())
        #print('Number of classes:', num_classes)

        train_loader, test_loader = get_dataloaders(train_data, test_data, batch_size=batch_size)

        model = models.MLP_Mult(input_shape=train_data.shape[1] - 1, num_classes=num_classes).to(DEVICE).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.CrossEntropyLoss()

        model = train_torch_model(
            model=model,
            num_epochs=epochs,
            train_loader=train_loader,
            criterion=loss_fn,
            optimizer=optimizer,
            DEVICE=DEVICE, logoutput=False
        )

        #utils.test_torch_model(model, test_loader, DEVICE=DEVICE)
        y_test, y_pred = get_all_labels_all_preds(model, test_loader, DEVICE = "cpu")

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        for metric in metrics:
            print(metric, end=' ')
            # Handle accuracy separately
            if metric == 'accuracy':
                results[metric].append(report['accuracy'])
                print(report['accuracy'])
            # Handle micro avg
            elif metric in ['micro avg']:
                micro_f1 = f1_score(y_test, y_pred, average='micro', zero_division=0)
                results[metric].append(micro_f1)
                print(micro_f1)
            # Handle weighted avg, macro avg, micro avg
            elif metric in ['weighted avg', 'macro avg']:
                results[metric].append(report[metric]['f1-score'])
                print(report[metric]['f1-score'])
            # Handle per-class metrics (e.g., 'precision', 'recall', 'f1-score')
            #else:
            #    # Compute average across all classes
            #    class_scores = [report[label][metric] for label in report if label not in ['accuracy', 'macro avg', 'weighted avg', 'micro avg']]
            #    results[metric].append(np.mean(class_scores))

    # Compute mean and std
    summary = {
        metric: np.mean(scores) #{ 'mean': np.mean(scores),'std': np.std(scores)} 
        for metric, scores in results.items()
    }
    print('Avg: ')
    print(summary)
    return summary

