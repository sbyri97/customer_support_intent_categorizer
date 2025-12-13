# customer_support_intent_categorizer
To run this locally follow these steps:

# Create the virtual environment
python3 -m venv venv

# Activate it (Mac/Linux)
source venv/bin/activate

# Activate it (Windows PowerShell)
venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Download the spaCy model
python -m spacy download en_core_web_sm