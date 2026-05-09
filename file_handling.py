from datetime import date
from datetime import datetime
import file_handling
import fuzzy_logic
import ipywidgets as widgets
from IPython.display import display
import importlib
import json
import kaggle
import metric_calc
import numpy as np
import os
import pandas as pd
import pathlib
from prettytable import PrettyTable
import requests
import torch

def cuda_load():
    #The following code checks if your system has CUDA enabled. This allows you to use an available GPU for AI training and other functions.
    cuda_available = torch.cuda.is_available()
    
    if cuda_available:
        print("CUDA (GPU) is available.")
        device = torch.device("cuda")         
        print("CUDA device name:", torch.cuda.get_device_name())
        print("CUDA capability:", torch.cuda.get_device_capability())
        print("CUDA memory allocated:", torch.cuda.memory_allocated())
        print("CUDA memory cached:", torch.cuda.memory_reserved())
    else:
        print("CUDA (GPU) is not available. Using CPU instead.")
        device = torch.device("cpu")

def select_dataset():

    selected_file = ''
    
    def on_file_but_clicked(button_widget):
        global df, dataset_group, dataset_name, full_path
        with file_output:
            file_output.clear_output()
            selected_file = file_dropdown.value
            full_path = os.path.join(base_folder, selected_file)
            dataset_group, dataset_name = selected_file.split("###")
            print(f"✅ You selected: {selected_file}")
            print(f" Dataset Group: {dataset_group}")
            print(f" Dataset Name: {dataset_name}")
    
    # Set your base folder (change this if needed)
    base_folder = "./Datasets"
    
    # Get all files from the folder
    files = [f for f in os.listdir(base_folder) if os.path.isfile(os.path.join(base_folder, f))]
    
    # Create a dropdown to select one
    file_dropdown = widgets.Dropdown(
        options = files,
        description = "Select file:",
        disabled = False )
    
    display(file_dropdown)
    
    # Button to confirm selection
    file_button = widgets.Button(description="Load File")
    file_output = widgets.Output()
    
    file_button.on_click(on_file_but_clicked)
    display(file_button, file_output)

    seperator_dropdown = widgets.Dropdown(
    options=[(','), (';'), ('|')],
    description="Select file seperator:",
    disabled = False )

    display(seperator_dropdown)

    def on_sep_but_clicked(button_widget):
        global selected_seperator
        with sep_output:
            sep_output.clear_output()
            selected_seperator = seperator_dropdown.value
            print(f"✅ You selected: {selected_seperator}")
    # Button to confirm selection
    sep_button = widgets.Button(description="Select Sepearator")
    sep_output = widgets.Output()

    sep_button.on_click(on_sep_but_clicked)
    display(sep_button, sep_output)

    results = []
    results.append(file_dropdown)
    results.append(seperator_dropdown)
    return(results)

def select_for_comapre():
    
    def on_file_but_clicked(button_widget):
        global df, dataset_group, dataset_name, full_path
        with file_output:
            file_output.clear_output()
            selected_file = file_dropdown.value
            full_path = os.path.join(base_folder, selected_file)
            dataset_group, dataset_name = selected_file.split("###")
            print(f"✅ You selected: {selected_file}")
            print(f" Dataset Group: {dataset_group}")
            print(f" Dataset Name: {dataset_name}")
    
    # Set your base folder (change this if needed)
    base_folder = "./Datasets"
    
    # Get all files from the folder
    files = [f for f in os.listdir(base_folder) if os.path.isfile(os.path.join(base_folder, f))]
    
    # Create a dropdown to select one
    file_dropdown = widgets.Dropdown(
        options = files,
        description = "Select dataset for Comparison:",
        disabled = False )
    
    display(file_dropdown)
    
    # Button to confirm selection
    file_button = widgets.Button(description="Load File")
    file_output = widgets.Output()
    
    file_button.on_click(on_file_but_clicked)
    display(file_button, file_output)

    return file_dropdown
    

def get_dataset(selected_file, selected_seperator):
    # Now that a valid dataset has been selected, read it into a DataFrame
    # Need to wrap my string to be a path obj. Such that I can use this Lib it seems
    base_folder = "./Datasets"
    full_path = os.path.join(base_folder, selected_file)
    path_obj = pathlib.Path(full_path)
    extension = path_obj.suffix.lower()

    if extension == '.csv':
        #print(f"Reading {full_path} as CSV...")
        df = pd.read_csv(full_path, sep=selected_seperator)
    
    elif extension == '.parquet':
        #print(f"Reading {full_path} as Parquet...")
        # Note: Requires 'pyarrow' or 'fastparquet' installed\
        #It looks like Parquet will ignore the separator type?
        df = pd.read_parquet(full_path)
    else:
        raise ValueError(f"Unsupported file format: {extension}")

    #print(df.head(5))
    return df