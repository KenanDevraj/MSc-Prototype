import json
def write_json(dataset_group, results):

    # 2. Initialize the nested structure
    # We start with the top-level "IoT-23" key
    json_output = {dataset_group: {}}
    
    # 3. Loop through the table and populate the dictionary
    for row in results:
        metric_name = row[0]
        
        # Create the nested entry for this specific metric
        json_output[dataset_group][metric_name] = {
            "Result": row[1],
            "Classification": row[2],
            "Score": row[3]
        }
    
    # 4. Write to file
    with open("data.json", "w") as f:
        json.dump(json_output, f, indent=4)
    
    # 5. Print to screen to verify
    print(json.dumps(json_output, indent=4))