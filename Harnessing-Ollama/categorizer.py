import ollama
from pathlib import Path

model = "llama3.2"

# Paths to input and output files
PROJECT_DIR = Path(__file__).resolve().parent
input_file = PROJECT_DIR / "data" / "grocery_list.txt"
output_file = PROJECT_DIR / "data" / "categorized_grocery_list.txt"


# Check if the input file exists
if not input_file.exists():
    print(f"Input file '{input_file}' not found.")
    exit(1)


# Read the uncategorized grocery items from the input file
items = input_file.read_text().strip()


# Prepare the prompt for the model
prompt = f"""
You are an assistant that categorizes and sorts grocery items.

Here is a list of grocery items:

{items}

Please:

1. Categorize these items into appropriate categories such as Produce, Dairy, Meat, Bakery, Beverages, etc.
2. Sort the items alphabetically within each category.
3. Present the categorized list in a clear and organized manner, using bullet points or numbering.

"""


# Send the prompt and get the response
try:
    response = ollama.generate(model=model, prompt=prompt)
    generated_text = response.get("response", "")
    print("==== Categorized List: ===== \n")
    print(generated_text)

    # Write the categorized list to the output file
    output_file.write_text(generated_text.strip())

    print(f"Categorized grocery list has been saved to '{output_file}'.")
except Exception as e:
    print("An error occurred:", str(e))
