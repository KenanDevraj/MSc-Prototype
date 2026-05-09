import skfuzzy as fuzz
import numpy as np
from skfuzzy import control as ctrl

#-----------DATA READINESS---------------

#Authenticity Fuzzy Logic
def authentication(auth_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 1), 'auth')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 5.1, 0.1), 'score', defuzzify_method='mom')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trapmf(score.universe, [3.5, 4.8, 5.0, 5.0])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['auth'] = auth_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, auth_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, auth_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, auth_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, auth_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, auth_metric), }
    
    if auth_metric < input.universe.min(): 
        auth_class = "Very Low"
    elif auth_metric > input.universe.max():
        auth_class = "Very High"
    else:
        auth_class = max(membership_values, key=membership_values.get)
        
    auth_score = str(round(sim.output['score'],2))
    
    #print(f"Auth Count: {auth_metric}")
    #print(f"Classification: {auth_class}")
    #print(f"Fuzzy Impact Score: {auth_score}")
    #print("*------------------------------------------------*")

    auth_fuzzy_data = []
    auth_fuzzy_data.append('Authentication')
    auth_fuzzy_data.append(auth_metric)
    auth_fuzzy_data.append(auth_class)
    auth_fuzzy_data.append(auth_score)
    return auth_fuzzy_data

#Availability Calculation and Fuzzy Logic

def availability(access_time_sec, auth_difficulty, uptime_sec):
    #The difficulty score for access and the access time are treated as "Friction Factors" or penalties.
    #The Uptime is treated as a score out of a 100 and degraded by the Friction Factors
    base_availability = uptime_sec / 100
    auth_impact = (11 - auth_difficulty) / 10 
    access_impact = 1 / (1 + (access_time_sec / 10)) 
    # Final calculation of the availability
    effective_availability = base_availability * auth_impact * access_impact
    availability_metric = round(effective_availability * 100, 2)
    
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 100, 1), 'availability')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']  = fuzz.trapmf(input.universe, [0, 0, 5.48, 15.07])
    input['low']       = fuzz.trimf(input.universe, [4.93, 20.0, 40.0])
    input['average']   = fuzz.trimf(input.universe, [30.14, 49.86, 69.86])
    input['high']      = fuzz.trimf(input.universe, [60.0, 80.0, 94.52])
    input['very high'] = fuzz.trapmf(input.universe, [84.93, 94.79, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 5.1, 0.1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trapmf(score.universe, [3.5, 4.8, 5.0, 5.0])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['availability'] = availability_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, availability_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, availability_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, availability_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, availability_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, availability_metric), }
    
    if availability_metric < input.universe.min(): 
        availability_class = "Very Low"
    elif availability_metric > input.universe.max():
        availability_class = "Very High"
    else:
        availability_class = max(membership_values, key= membership_values.get)
        
    availability_score = str(round(sim.output['score'],2))
    
    avail_fuzzy_data = []
    avail_fuzzy_data.append('Availability')
    avail_fuzzy_data.append(availability_metric)
    avail_fuzzy_data.append(availability_class)
    avail_fuzzy_data.append(availability_score)
    return avail_fuzzy_data

#Currentness Fuzzy Logic

def currentness(currentness_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 366, 5), 'currentness')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low'] = fuzz.trapmf(input.universe, [0, 0, 20, 55])
    input['low']      = fuzz.trimf(input.universe, [18, 73, 146])
    input['average']  = fuzz.trimf(input.universe, [110, 182, 255])
    input['high']     = fuzz.trimf(input.universe, [219, 292, 345])
    input['very high'] = fuzz.trapmf(input.universe, [310, 346, 365, 365])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 5.1, 0.1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trapmf(score.universe, [3.5, 4.8, 5.0, 5.0])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['currentness'] = currentness_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, currentness_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, currentness_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, currentness_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, currentness_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, currentness_metric), }
    
    if currentness_metric < input.universe.min(): 
        currentness_class = "Very Low"
    elif currentness_metric > input.universe.max():
        currentness_class = "Very High"
    else:
        currentness_class = max(membership_values, key=membership_values.get)
        
    currentness_score = str(round(sim.output['score'],2))

    curr_fuzzy_data = []
    curr_fuzzy_data.append('Currentness')
    curr_fuzzy_data.append(currentness_metric)
    curr_fuzzy_data.append(currentness_class)
    curr_fuzzy_data.append(currentness_score)
    return curr_fuzzy_data

#Cost Calculation and Fuzzy Logic

def cost( acquisition_cost, induction_cost, inconsistency_cost):

    weighted_a = acquisition_cost * 0.50 * 3
    weighted_m = induction_cost * 0.35 * 3
    weighted_i = inconsistency_cost * 0.15 * 3
    
    cost_metric = weighted_a + weighted_m + weighted_i
    
    #Currentness Fuzzy Logic
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 300000, 5), 'cost')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']  = fuzz.trapmf(input.universe, [0, 0, 20000, 55000])
    input['low']       = fuzz.trimf(input.universe, [18000, 73000, 146000])
    input['average']   = fuzz.trimf(input.universe, [110000, 182000, 255000])
    input['high']      = fuzz.trimf(input.universe, [219000, 292000, 345000])
    input['very high'] = fuzz.trapmf(input.universe, [310000, 346000, 365000, 365000])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 5.1, 0.1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trapmf(score.universe, [3.5, 4.8, 5.0, 5.0])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['cost'] = cost_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, cost_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, cost_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, cost_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, cost_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, cost_metric), }
    
    if cost_metric < input.universe.min(): 
        cost_class = "Very Low"
    elif cost_metric > input.universe.max():
        cost_class = "Very High"
    else:
        cost_class = max(membership_values, key=membership_values.get)
        
    cost_score = str(round(sim.output['score'],2))

    cost_fuzzy_data = []
    cost_fuzzy_data.append('Cost')
    cost_fuzzy_data.append(cost_metric)
    cost_fuzzy_data.append(cost_class)
    cost_fuzzy_data.append(cost_score)
    return cost_fuzzy_data

#Expiration Fuzzy Logic
def expiration(expiration_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 366, 5), 'currentness')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very high'] = fuzz.trapmf(input.universe, [0, 0, 20, 55])
    input['high']      = fuzz.trimf(input.universe, [18, 73, 146])
    input['average']  = fuzz.trimf(input.universe, [110, 182, 255])
    input['low']     = fuzz.trimf(input.universe, [219, 292, 345])
    input['very low'] = fuzz.trapmf(input.universe, [310, 346, 365, 365])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 5.1, 0.1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trapmf(score.universe, [3.5, 4.8, 5.0, 5.0])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['currentness'] = expiration_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, expiration_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, expiration_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, expiration_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, expiration_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, expiration_metric), }
    
    if expiration_metric < input.universe.min(): 
        expiration_class = "Very Low"
    elif expiration_metric > input.universe.max():
        expiration_class = "Very High"
    else:
        expiration_class = max(membership_values, key=membership_values.get)
        
    expiration_score = str(round(sim.output['score'],2))

    expiration_fuzzy_data = []
    expiration_fuzzy_data.append('Expiration')
    expiration_fuzzy_data.append(expiration_metric)
    expiration_fuzzy_data.append(expiration_class)
    expiration_fuzzy_data.append(expiration_score)
    return expiration_fuzzy_data

#Quantity Fuzzy Logic
def quantity(quantity_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 1000001, 1000), 'quantity')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low'] = fuzz.trimf(input.universe, [0, 0, 50000])
    input['low'] = fuzz.trimf(input.universe, [10000, 100000, 250000])
    input['average'] = fuzz.trimf(input.universe, [150000, 400000, 650000])
    input['high'] = fuzz.trimf(input.universe, [500000, 800000, 1000000])
    input['very high'] = fuzz.trapmf(input.universe, [750000, 900000, 1000000, 1000000])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['quantity'] = quantity_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, quantity_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, quantity_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, quantity_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, quantity_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, quantity_metric),
    }
    
    if quantity_metric < input.universe.min(): 
        quantity_class = "Very Low"
    elif quantity_metric > input.universe.max():
        quantity_class = "Very High"
    else:
        quantity_class = max(membership_values, key=membership_values.get)
        
    quantity_score = str(round(sim.output['score'],2))

    quan_fuzzy_data = []
    quan_fuzzy_data.append('Quantity')
    quan_fuzzy_data.append(quantity_metric)
    quan_fuzzy_data.append(quantity_class)
    quan_fuzzy_data.append(quantity_score)
    return quan_fuzzy_data

#------------DATA OPTIMISATION----------------
def class_balance(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 10), 'balance')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['balance'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Class Balance')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data

def diversity(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 10), 'diversity')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['diversity'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Diversity')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data

def intersec(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 10), 'intersec')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['intersec'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Intersectional Representation')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data

def range(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 1001, 10), 'range')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']  = fuzz.trimf(input.universe, [0, 0, 150])
    input['low']       = fuzz.trimf(input.universe, [50, 200, 400])
    input['average']   = fuzz.trimf(input.universe, [300, 500, 700])
    input['high']      = fuzz.trimf(input.universe, [600, 800, 950])
    input['very high'] = fuzz.trapmf(input.universe, [850, 950, 1000, 1000])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['range'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Range')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data

def veracity(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 10), 'veracity')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['veracity'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Veracity')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data

def anonymisation(balance_metric):
    # 1. Define the absolute min and max values for the Fuzzy Logic
    input = ctrl.Antecedent(np.arange(0, 101, 10), 'anonymisation')
    # 2. Define Fuzzy logic Input ranges, These ranges overlap intentionally to approximate where the input value will be placed
    input['very low']     = fuzz.trimf(input.universe, [0, 0, 15])
    input['low']    = fuzz.trimf(input.universe, [5, 20, 40])
    input['average'] = fuzz.trimf(input.universe, [30, 50, 70])
    input['high']    = fuzz.trimf(input.universe, [60, 80, 95])
    input['very high']  = fuzz.trapmf(input.universe, [85, 95, 100, 100])
    
    # 3. Define Output Ranges, this will later map to the above-mentioned Input ranges
    score = ctrl.Consequent(np.arange(0, 6, 1), 'score')
    # 4. Define an impact range, in this case we want a 5 star rating so we open a range from 0 - 5
    score['low'] = fuzz.trimf(score.universe, [0, 0, 2])
    score['medium'] = fuzz.trimf(score.universe, [1, 2.5, 4])
    score['high'] = fuzz.trimf(score.universe, [3, 5, 5])
    
    # 5. Map the Input Ranges to the Output ranges
    rule1 = ctrl.Rule(input['very low'] | input['low'], score['low'])
    rule2 = ctrl.Rule(input['average'], score['medium'])
    rule3 = ctrl.Rule(input['high'] | input['very high'], score['high'])
    
    # 5. The Engine
    ctrl_system = ctrl.ControlSystem([rule1, rule2, rule3])
    sim = ctrl.ControlSystemSimulation(ctrl_system)
    
    # 6. Compile based on the parameters set above
    sim.input['anonymisation'] = balance_metric
    sim.compute()
    
    # We check the membership level for each category and pick the highest one
    membership_values = {
        "Very Low": fuzz.interp_membership(input.universe, input['very low'].mf, balance_metric),
        "Low": fuzz.interp_membership(input.universe, input['low'].mf, balance_metric),
        "Average": fuzz.interp_membership(input.universe, input['average'].mf, balance_metric),
        "High": fuzz.interp_membership(input.universe, input['high'].mf, balance_metric),
        "Very High": fuzz.interp_membership(input.universe, input['very high'].mf, balance_metric),
    }
    
    if balance_metric < input.universe.min(): 
        balance_class = "Very Low"
    elif balance_metric > input.universe.max():
        balance_class = "Very High"
    else:
        balance_class = max(membership_values, key=membership_values.get)
        
    balance_score = str(round(sim.output['score'],2))

    bal_fuzzy_data = []
    bal_fuzzy_data.append('Sensitive Features')
    bal_fuzzy_data.append(balance_metric)
    bal_fuzzy_data.append(balance_class)
    bal_fuzzy_data.append(balance_score)
    return bal_fuzzy_data