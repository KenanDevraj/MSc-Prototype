#Libraries - please keep in alphabetical order
from datetime import date
from datetime import datetime
import ipywidgets as widgets
import pathlib
from IPython.display import display
import importlib
import json
import kaggle
import numpy as np
import os
import pandas as pd
from prettytable import PrettyTable
import requests
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import spacy
import torch

# AUTHENTICITY - Are there any valid references for the selected dataset?
def authenticity(dataset_name, dataset_group, per_page=50, max_results=100):
    base_url = "https://api.openalex.org/works"
    params = {
        "search": dataset_name,
        "per-page": per_page
    }
    results = []
    cursor = "*"

    while len(results) < max_results:
        params["cursor"] = cursor
        response = requests.get(base_url, params=params)
        data = response.json()
        results.extend(data.get('results', []))
        cursor = data.get('meta', {}).get('next_cursor')
        if not cursor:
            break

    df = pd.DataFrame([
        {
            "title": r["title"],
            "publication_year": r.get("publication_year"),
            "doi": r.get("doi"),
            "cited_by_count": r.get("cited_by_count"),
            "url": r["id"]
        }
        for r in results
    ])

    num_of_refs = len(df)

    #print(f"Found {len(df)} papers mentioning '{dataset_group}'")
    #print("Printing 10 most recent references:")
    #print(df.sort_values('publication_year', ascending=False).head(10))


    return num_of_refs

# AVAILABILITY - How available is the cybersecurity dataset based on Access Time, Authentication and Uptime
def availability():
    access_time = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=10,       # Maximum value
        step=1,        # Increment
        description='Access Time(sec):',
        orientation='horizontal' , 
        style={'description_width': 'initial'}
    )
    
    authentication = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=10,       # Maximum value
        step=1,        # Increment
        description='Authentication(difficulty):',
        orientation='horizontal' , 
        style={'description_width': 'initial'} 
    )
    
    uptime = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=100,       # Maximum value
        step=1,        # Increment
        description='Uptime(%):',
        orientation='horizontal',
        style={'description_width': 'initial'}
    )
    print("*---------------Availability---------------*")
    display(access_time)
    display(authentication)
    display(uptime)

    availability = []
    availability.append(access_time)
    availability.append(authentication)
    availability.append(uptime)

    return availability

# COST - How expensive is the cybersecurity dataset based on Data Acquisition Cost, Model Induction, Data Inconsistencies
def cost():
    data_aquisition = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=100000,       # Maximum value
        step=10,        # Increment
        description='Data Aquisition(Rands):',
        orientation='horizontal' ,
        style={'description_width': 'initial'} 
    )
    
    model_induction = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=100000,       # Maximum value
        step=10,        # Increment
        description='Model Induction(Rands):',
        orientation='horizontal' , 
        style={'description_width': 'initial'}
    )
    
    data_inconsistency = widgets.IntSlider(
        value=0,      # Default value
        min=0,         # Minimum value
        max=100000,       # Maximum value
        step=10,        # Increment
        description='Data Inconsistency Costs(Rands):',
        orientation='horizontal', 
        style={'description_width': 'initial'} 
    )
    print("*---------------Cost---------------*")
    display(data_aquisition)
    display(model_induction)
    display(data_inconsistency)

    cost = []
    cost.append(data_aquisition)
    cost.append(model_induction)
    cost.append(data_inconsistency)

    return cost

#Currentness - How long since this dataset was published?
def currentness(dataset_group):
    url = "https://zenodo.org/api/records"
    params = {
        "q": f'metadata.title:"{dataset_group}"',
        "size": 5
    }

    r = requests.get(url, params=params)
    r.raise_for_status()
    data = r.json()

    if data["hits"]["total"] == 0:
        meta = None

    record = data["hits"]["hits"][0]
    meta = record["metadata"]

    if meta is not None:
    #We found a publication date via the Zenodo API
        publication_date_str = meta['publication_date']
        publication_date = datetime.strptime(publication_date_str, "%Y-%m-%d")
        today = datetime.today()
        currentness_metric = (today - publication_date).days
        print(f"✅ {str((today - publication_date).days)} days since the dataset publication.")
        return currentness_metric
    else:
    #No publication date found, this can be common if this information is not populated
    #Thus we request that the user provide the date for the created
    
        #Create the date picker
        expiry_picker = widgets.DatePicker(
            description='Select the dataset creation date:',
            disabled=False
        )
    
        # Output area
        output = widgets.Output()
    
        # Callback function triggered automatically
        def on_date_change(change):
            global days_since
            with output:
                output.clear_output()
                selected_date = change['new']  # The newly selected date
                if selected_date is None:
                    print("⚠️ Please select a date.")
                    return
            
                today = date.today()
            
                if selected_date > today:
                    print(f"⏰ The selected date ({selected_date}) must be in the past!")
                else:
                    days_since = (today - selected_date).days
                    currentness_metric = days_since
                    print(f"📅 Expiry date: {selected_date}")
                    print(f"✅ {days_since} days since the dataset publication.")
    
        # Link the observer to the 'value' property
        expiry_picker.observe(on_date_change, names='value')
    
        # Display the widget
        display(expiry_picker, output)

#EXPIRATION - How many days until the dataset is no longer usable
#Create the date picker
def expiration():
    expiry_picker = widgets.DatePicker(
        description='Select the dataset expiry date:',
        disabled=False
    )
    
    # Output area
    output = widgets.Output()
    
    # Callback function triggered automatically
    def on_date_change(change):
        global expiration, expiration_metric
        with output:
            output.clear_output()
            selected_date = change['new']  # The newly selected date
            if selected_date is None:
                print("⚠️ Please select a date.")
                return
            
            today = date.today()
            
            if selected_date <= today:
                print(f"⏰ The selected date ({selected_date}) must be in the future!")
            else:
                expiration_metric = (selected_date - today).days
                expiration = str(expiration_metric) + " days"
                print(f"📅 Expiry date: {selected_date}")
                print(f"✅ {expiration_metric} days left until expiration.")
    
    # Link the observer to the 'value' property
    expiry_picker.observe(on_date_change, names='value')
    
    # Display the widget
    display(expiry_picker, output)
    return expiry_picker

def get_feature_types(df):
    #First, we need to determine which columns in the dataset are Quantitative or Categorical
#This is because some of the Optimisation Metrics only make sense on a type of feature. e.g Range does not make much sense on a Categorical Field

    dataframe_col_types = []
    threshold = 0.05

    for column in df.columns:
    
        series = df[column]
        num_unique = series.nunique()
        total_rows = len(df)
        
        # 1. Check Data Type
        data_type = series.dtype
        is_object_or_category = data_type in ['object', 'category']
    
        # 2. Check Cardinality (Unique vs Total)
        is_low_cardinality = (num_unique / total_rows) <= threshold
        
        #print(f"--- Feature: {column} ---")
        #print(f"DType: {data_type}")
        #print(f"Unique Count: {num_unique} (Total Rows: {total_rows})")
        
        # Conclusion based on common heuristics
        if data_type == 'category':
            dataframe_col_types.append((column,"Categorical"))
            #print("**Conclusion:** Explicitly defined as CATEGORICAL.\n")
        elif is_low_cardinality and is_object_or_category:
            dataframe_col_types.append((column,"Categorical"))
            #print(f"**Conclusion:** Likely CATEGORICAL (Low Cardinality & Type is {data_type}).\n")
            #print("Top 5 Value Counts:\n")
            #print(series.value_counts().head(5))
        else:
            dataframe_col_types.append((column,"Numerical"))
            #print("**Conclusion:** Likely NUMERIC or CONTINUOUS TEXT (High Cardinality).\n")

    return dataframe_col_types

#CLASS BALANCE - Review the Categorical Features and determine the average balance
def class_balance(df, dataframe_col_types):

    balances = []
    
    for col in dataframe_col_types:
        column_name = col[0]  
        col_type = col[1]
    
        if col_type == 'Categorical':    
            
            #print(f"Column: {column_name} | Type: {col_type}")
            top_class_ratio = df[column_name].value_counts(normalize=True).max()
            balances.append(top_class_ratio)
            #print(f"Column '{col}' top class ratio: {top_class_ratio:.2%}")
    
    balance_metric = round(np.mean(balances) * 100 , 5)
    return balance_metric
    #print(f"\nAverage Top-Class Concentration: {balance_metric}%")

#DIVERSITY - Review the Numerical Features and determine the number of unique values
def diversity(df, dataframe_col_types):
    
    diversities = []
    
    for col in dataframe_col_types:
        column_name = col[0]  
        col_type = col[1]
    
        if col_type == 'Numerical':    
            
            #print(f"Column: {column_name} | Type: {col_type}")
            diversity = df[column_name].nunique() / len(df)
            diversities.append(diversity)
            #print(f"Column '{col}' top class ratio: {diversity:.2%}")
    
    diversity_metric = round(np.mean(diversities) * 100 , 5)
    #print(f"\nAverage Diversity: {diversity_metric}%")
    return diversity_metric

#Intersectional Representation
def intersectional_representation(df, dataframe_col_types):

    feature_averages = []

    for col_1 in dataframe_col_types:
        column_name_1 = col_1[0]  
        col_type_1 = col_1[1]
        
        for col_2 in dataframe_col_types:
            column_name_2 = col_2[0]  
            col_type_2 = col_2[1]
            
            if column_name_1 != column_name_2 and col_type_1 == 'Categorical' and col_type_2 == 'Categorical':
                # Group by multiple columns and get the size (count)
                intersectional_counts = df.groupby([column_name_1, column_name_2]).size().reset_index(name='Count')
                # Calculate the percentage of the total dataset
                total_rows = len(df)
                intersectional_counts['Representation %'] = (intersectional_counts['Count'] / total_rows) * 100
                feature_averages.append(np.mean(intersectional_counts['Representation %']))
                #print(intersectional_counts)

    intersec_metric = np.mean(feature_averages)
    return intersec_metric

#Range Metric
def range(df, dataframe_col_types):
    ranges = []
    for col in dataframe_col_types:
        column_name = col[0]  
        col_type = col[1]
    
        if col_type == 'Numerical':
            try:
            # Convert min and max to numeric specifically for this calculation
                col_min = df[column_name].min()
                col_max = df[column_name].max()
                data_range = float(col_max) - float(col_min)

            except (ValueError, TypeError) as e:
                data_range = 0
            ranges.append(data_range)
    range_metric = round(np.mean(ranges),4)
    return range_metric

def veracity(df, dataframe_col_types):
    #VERACITY - Review the Numerical Features and determine the ratio of null/incorrect values
    veracities = []
    
    for col in dataframe_col_types:
        column_name = col[0]  
        col_type = col[1]
    
        if col_type == 'Numerical':    
            
            #print(f"Column: {column_name} | Type: {col_type}")
            null_counts = df[column_name].isnull().sum()
            dash_counts = (df[column_name] == "-").sum()
    
            veracity = 1 - ((null_counts+dash_counts)/len(df))
            veracities.append(veracity)
            #print(f"Column '{col}' top class ratio: {veracity:.5%}")
    
    veracity_metric = round(np.mean(veracities) * 100 , 5)
    #print(f"\nAverage Veracity: {veracity_metric}%")
    return veracity_metric

def sensitive_features(df):
    
    nlp = spacy.load("en_core_web_trf")
    config = {"phrase_matcher_matches": None, "validate": True}
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    
    # Add patterns for technical sensitive fields
    patterns = [
        {"label": "IP_ADDRESS", "pattern": [{"TEXT": {"REGEX": r"(\d{1,3}\.){3}\d{1,3}"}}]},
        {"label": "SECRET_KEY", "pattern": [{"TEXT": {"REGEX": r"AKIA[0-9A-Z]{16}"}}]}
    ]
    ruler.add_patterns(patterns)
    
    # Dictionary to store our findings: { "ColumnName": {"Label1", "Label2"} }
    sensitive_cols = 0
    sensitive_report = {}
    subset_df = df.head(10)
    
    for col in subset_df.columns:
        found_in_col = set()
        
        # We use nlp.pipe for faster processing of multiple texts
        # Converting the column to strings just in case there are NaNs or Ints
        texts = subset_df[col].astype(str).tolist()
        
        # nlp.pipe is more efficient than calling nlp() in a loop
        for doc in nlp.pipe(texts):
            for ent in doc.ents:
                found_in_col.add(ent.label_)
        
        if found_in_col:
            sensitive_cols = sensitive_cols + 1
            sensitive_report[col] = found_in_col
            #print(f"⚠️ [WARNING] Column '{col}' contains: {', '.join(found_in_col)}")
        #else:
            #print(f"✅ Column '{col}' appears clean.")

    total_cols = df.shape[1]
    return (sensitive_cols/total_cols * 100), sensitive_report