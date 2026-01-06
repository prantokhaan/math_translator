import json

# Read the JSON file
with open('./train.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

# Check if it's a list (array) or dictionary
if isinstance(data, list):
    print(f"JSON এ আইটেম সংখ্যা: {len(data)} টি")
    
