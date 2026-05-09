import numpy as np
import pandas as pd
def replace_nulls(df):

   # for col in df.columns:
    #     null_count = (df[col] == '-').sum()
     #    print(f"Column '{col}' has {null_count} null values")

    for col in df.columns:
        
        null_count = (df[col] == '-').sum()

        if null_count > 0:
            valid_values = df[col][df[col] != '-']
            if len(valid_values) > 0:
                df[col] = df[col].apply(lambda x: np.random.choice(valid_values) if x == '-' else x)
                print(f"Warning: Column '{col}' contains {null_count} null values. Replacing with random value in feature.")
            else:
                print(f"Warning: Column '{col}' is entirely empty/dashes. Dropping Feature.")
                df = df.drop(col, axis=1)

    print("*--------------------*")
    for col in df.columns:
        null_count = (df[col] == '-').sum()
        print(f"Column '{col}' has {null_count} null values")

    print("*--------------------*")
    print("Writing to the 'Generated Datasets' Folder")
    df.to_csv('Generated Datasets/clean_dataset.csv', index=False)


