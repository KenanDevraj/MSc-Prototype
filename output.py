import json
import matplotlib.pyplot as plt
import numpy as np
from prettytable import PrettyTable
from IPython.display import display, HTML

def output_readiness_table(read_results):
    # 2. Define the column widths and the separator line
    # Widths: 31, 11, 16, 14
    line = f"+{'-'*31}+{'-'*21}+{'-'*16}+{'-'*14}+"
    
    # 3. Print the Table
    print(line)
    # Header Row: ^ means center aligned
    print(f"| {'Data Readiness Metrics':^29} | {'Result':^19} | {'Classification':^14} | {'Score(Fuzzy)':^12} |")
    print(line)
    
    # Data Rows: < means left aligned, ^ means center
    for row in read_results:
        print(f"| {row[0]:<29} | {row[1]:^19} | {row[2]:^14} | {row[3]:^12} |")
    
    print(line)
    summary_row = get_summary_row(read_results)
    print(f"| {summary_row[0]:<29} | {summary_row[1]:^19} | {summary_row[2]:^14} | {summary_row[3]:^12} |")
    print(line)

def output_opt_table(opt_results):
    # 2. Define the column widths and the separator line
    # Widths: 31, 11, 16, 14
    line = f"+{'-'*31}+{'-'*21}+{'-'*16}+{'-'*14}+"
    
    # 3. Print the Table
    print(line)
    # Header Row: ^ means center aligned
    print(f"| {'Data Optimisation Metrics':^29} | {'Result':^19} | {'Classification':^14} | {'Score(Fuzzy)':^12} |")
    print(line)
    
    # Data Rows: < means left aligned, ^ means center
    for row in opt_results:
        print(f"| {row[0]:<29} | {row[1]:^19} | {row[2]:^14} | {row[3]:^12} |")
    
    print(line)
    summary_row = get_summary_row(opt_results)
    print(f"| {summary_row[0]:<29} | {summary_row[1]:^19} | {summary_row[2]:^14} | {summary_row[3]:^12} |")
    print(line)

def output_anon_table(anon_results):
    # 2. Define the column widths and the separator line
    # Widths: 31, 11, 16, 14
    line = f"+{'-'*31}+{'-'*21}+{'-'*16}+{'-'*14}+"
    
    # 3. Print the Table
    print(line)
    # Header Row: ^ means center aligned
    print(f"| {'Data Anonymisation Metrics':^29} | {'Result':^19} | {'Classification':^14} | {'Score(Fuzzy)':^12} |")
    print(line)
    
    # Data Rows: < means left aligned, ^ means center
    for row in anon_results:
        print(f"| {row[0]:<29} | {row[1]:^19} | {row[2]:^14} | {row[3]:^12} |")
    
    print(line)
    summary_row = get_summary_row(anon_results)
    print(f"| {summary_row[0]:<29} | {summary_row[1]:^19} | {summary_row[2]:^14} | {summary_row[3]:^12} |")
    print(line)

#Get Summary Data
def get_summary_row(data):
    
    # 1. Configuration & Mapping
    class_map = {
        "Very Low": 1, "Low": 2, "Average": 3, "High": 4, "Very High": 5
    }
    # Reverse map to find the name from the calculated average
    rev_class_map = {v: k for k, v in class_map.items()}

    # 2. Extract values for math
    results = [row[1] for row in data]
    weights = [class_map.get(row[2], 0) for row in data]
    
    # Extract numerical scores (handling "0.72/5" or "0.0")
    scores = []
    for row in data:
        score_val = str(row[3]).split('/')[0]
        scores.append(float(score_val))

    # 3. Perform Calculations
    avg_result = sum(results) / len(results) if results else 0
    avg_weight = sum(weights) / len(weights) if weights else 0
    avg_score = sum(scores) / len(scores) if scores else 0

    nearest_val = min(rev_class_map.keys(), key=lambda x: abs(x - avg_weight))
    avg_label = rev_class_map[nearest_val]
    
    summary = []
    summary.append("Summary")
    summary.append("")
    summary.append(f"{avg_label}")
    summary.append(f"{avg_score:.2f}/5")

    return summary

def get_reccomendations(results):

    with open('datasets.json', 'r') as file:
            datasets = json.load(file)

    for result in results:
        if result[2] == "Very Low" or result[2] == "Low":
        
            try:
                # Find the dataset name with the highest float conversion of 'Score'
                winner_dataset = max(
                    (ds for ds in datasets if isinstance(datasets[ds], dict) and result[0] in datasets[ds]), 
                   key=lambda ds: float(datasets[ds][result[0]]["Score"])
                )

                if winner_dataset == "CSE-CIC-IDS2018":
                    link = "https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv"
                elif winner_dataset == "CTU":
                     link = "https://www.stratosphereips.org/datasets-ctu13"
                else:
                    link = "https://www.stratosphereips.org/datasets-iot23"
                
                display(HTML(result[0] + " was found to have a '" + result[2] + "' Classification. Please consider " + '<a href="'+ link +'">' + winner_dataset + '</a>'))
                
            except ValueError:
                return f"Metric '{result[0]}' not found in any dataset."


def output_readiness_radar_chart(results_1, current_group, compare_with_group):

    results_2 = []
    # 1. ENSURE ORDER MATCHES LABELS EXACTLY
    labels = np.array(['Availability', 'Authentication', 'Cost', 'Currentness', 'Expiration', 'Quantity'])

    with open('datasets.json', 'r') as file:
            datasets_json = json.load(file)

    for i in labels: 
        results_2.append(datasets_json[compare_with_group][i]["Score"])
        #print(datasets_json[compare_with_dataset][i]["Score"])
        
    # Match the order of variables to the order of labels above
    stats_1 = np.array([
        results_1[0][3], # Matches Availability
        results_1[1][3],         # Matches Authenticity
        results_1[2][3],         # Matches Cost
        results_1[3][3],  # Matches Currentness
        results_1[4][3],   # Matches Expiration
        results_1[5][3]      # Matches Quantity
    ]).astype(float)

    # Match the order of variables to the order of labels above
    stats_2 = np.array([
        results_2[0], # Matches Availability
        results_2[1],         # Matches Authenticity
        results_2[2],         # Matches Cost
        results_2[3],  # Matches Currentness
        results_2[4],   # Matches Expiration
        results_2[5],      # Matches Quantity
    ]).astype(float)

    # 2. Close the loop
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    stats_1_closed = np.concatenate((stats_1, [stats_1[0]]))
    stats_2_closed = np.concatenate((stats_2, [stats_2[0]]))
    
    # 3. Plotting
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Force the 0-5 scale
    ax.set_ylim(0, 5)
    ax.set_rgrids([1, 2, 3, 4, 5], labels=['1', '2', '3', '4', '5'], color='gray', size=8)
    
    # --- Draw Data 1 (Red) ---
    ax.fill(angles_closed, stats_1_closed, color='red', alpha=0.25, label=current_group)
    ax.plot(angles_closed, stats_1_closed, color='red', linewidth=2, marker='o')
    
    # --- Draw Data 2 (Blue) ---
    ax.fill(angles_closed, stats_2_closed, color='blue', alpha=0.25, label=compare_with_group)
    ax.plot(angles_closed, stats_2_closed, color='blue', linewidth=2, marker='o')
    
    # Add the values as text (Optional: only for stats_1 to avoid clutter, or adjust placement)
    for angle, stat in zip(angles, stats_1):
        ax.text(angle, stat + 0.3, f'{stat:.1f}', color='red', fontweight='bold', ha='center')
    
    for angle, stat in zip(angles, stats_2):
        ax.text(angle, stat + 0.3, f'{stat:.1f}', color='blue', fontweight='bold', ha='center')
    
    # Set the spikes/axes
    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    
    # Add a legend to distinguish the two charts
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.show()

def output_optimisation_radar_chart(results_1, current_group, compare_with_group):
    # 1. ENSURE ORDER MATCHES LABELS EXACTLY
    labels = np.array(['Class Balance', 'Diversity', 'Intersectional Representation', 'Range', 'Veracity'])

    with open('datasets.json', 'r') as file:
            datasets_json = json.load(file)
        
    # Match the order of variables to the order of labels above
    stats_1 = np.array([
        results_1[0][3], # Matches Availability
        results_1[1][3],         # Matches Authenticity
        results_1[2][3],         # Matches Cost
        results_1[3][3],  # Matches Currentness
        results_1[4][3],   # Matches Expiration
    ]).astype(float)

        # Match the order of variables to the order of labels above
    stats_2 = np.array([
        3, 
        3, 
        3, 
        3, 
        3, 
    ]).astype(float)

    # 2. Close the loop
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    stats_1_closed = np.concatenate((stats_1, [stats_1[0]]))
    stats_2_closed = np.concatenate((stats_2, [stats_2[0]]))
    
    # 3. Plotting
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Force the 0-5 scale
    ax.set_ylim(0, 5)
    ax.set_rgrids([1, 2, 3, 4, 5], labels=['1', '2', '3', '4', '5'], color='gray', size=8)
    
    # --- Draw Data 1 (Red) ---
    ax.fill(angles_closed, stats_1_closed, color='red', alpha=0.25, label=current_group)
    ax.plot(angles_closed, stats_1_closed, color='red', linewidth=2, marker='o')
    
    # --- Draw Data 2 (Blue) ---
    ax.fill(angles_closed, stats_2_closed, color='green', alpha=0.25, label='Optimal Metrics')
    ax.plot(angles_closed, stats_2_closed, color='green', linewidth=2, marker='o')
    
    # Add the values as text (Optional: only for stats_1 to avoid clutter, or adjust placement)
    for angle, stat in zip(angles, stats_1):
        ax.text(angle, stat + 0.3, f'{stat:.1f}', color='red', fontweight='bold', ha='center')
    
    for angle, stat in zip(angles, stats_2):
        ax.text(angle, stat + 0.3, f'{stat:.1f}', color='green', fontweight='bold', ha='center')
    
    # Set the spikes/axes
    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    
    # Add a legend to distinguish the two charts
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.show()

def output_anon_reccomendations(sensitive_report):

    line = f"+{'-'*21}+{'-'*37}+{'-'*42}+"
    
    # 3. Print the Table
    print(line)
    # Header Row: ^ means center aligned
    print(f"| {'Feature':^19} | {'Sensitive Data Type':^35} | {'Reccomended Anonymysation Technique':^40} |")
    print(line)

    for key, labels in sensitive_report.items():
        #print(f"Field: {key}")
        label_output = ''
        for label in labels:
            #print(f"  - Label: {label}")
            if label_output == '':
                label_output = label
            else:
                label_output = label_output + ', ' + label

        print(f"| {key:<19} | {label_output:^35} | {label_output:^40} |")
    
    # Data Rows: < means left aligned, ^ means center
    #for row in sensitive_report:
        #print(f"| {row[0]:<29} | {row[1]:^19} | {row[2]:^14}")