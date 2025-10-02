import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder


def get_selected_features_using_CMD(df, n=20):

    constant_columns = df.columns[df.nunique() == 1].tolist()
    df = df.drop(columns=constant_columns)
    # if df contain NaN, replace with mean
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # Separate the features and the label
    features = df.iloc[:, :-1]  # all columns except the last
    labels = df.iloc[:, -1]     # the last column

    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features)
    scaled_df = pd.DataFrame(scaled_features, columns=features.columns)
    df = pd.concat([scaled_df.reset_index(drop=True), labels.reset_index(drop=True)], axis=1) #final_df
    # after MinMax scale: #  if contain NaN, replace with 0 
    df.fillna(0, inplace=True) # optional may be

    mean_per_class = df.groupby('label').mean()
    # Calculate the overall mean of the DataFrame (excluding the 'Label' column)
    overall_mean = df.drop(columns=['label']).mean()

    mean_diff = mean_per_class - overall_mean
    mean_diff_abs = mean_diff.abs()
    # Compute column-wise sums
    column_sums = mean_diff_abs.sum()

    #Select the top n features with the highest sums
    top_features = column_sums.sort_values(ascending=False).head(n).index.tolist() 

    return top_features


def merge_lists_unique(list1, list2):
    """
    Merges two lists of strings, avoiding duplicates from the second list.
    
    Parameters:
    - list1: First list of strings.
    - list2: Second list of strings.
    
    Returns:
    - A merged list with unique elements from both lists.
    """
    set1 = set(list1)
    merged_list = list1 + [item for item in list2 if item not in set1]
    return merged_list



