# Customer Support Intent Categorizer

## Application Setup and Usage Guide

This document explains how to start the application how to train the models and how to use the Streamlit interface.

## Environment Setup

This project uses Python and a virtual environment is strongly recommended.

### Create Virtual Environment

Run the following command in the project root directory

```
python -m venv venv
```

Activate the virtual environment

On macOS or Linux

```
source venv slash bin slash activate
```

On Windows

```
venv backslash Scripts backslash activate
```

### Install Dependencies

Install all required Python packages using the requirements file

```
pip install -r requirements dot txt
```

## Data Preparation and Model Training

The application depends on trained models and a processed dataset. These steps must be completed once before launching the app.

### Add Dataset

Download the CFPB consumer complaints dataset and place the file in

data slash raw slash complaints dot csv

Only complaints with narrative text are used.

### Preprocess the Data

Run the data loading and preprocessing module

```
python -m src dot data underscore loader
```

This step cleans the text generates the text clean column and saves the processed dataset. This step may take several minutes and only needs to be run once.

### Train the Supervised Model

Run the supervised training module

```
python -m src dot models underscore supervised
```

This trains the TF IDF vectorizer and Logistic Regression classifier and saves the trained models.

### Train the Unsupervised Model

Run the unsupervised clustering module

```
python -m src dot models underscore unsupervised
```

This trains the TF IDF vectorizer dimensionality reducer and KMeans clustering model and saves them.

## Launching the Application

Once the models are trained the Streamlit application can be launched.

Run the following command from the project root

```
streamlit run streamlit underscore app dot py
```

A browser window will automatically open showing the application interface.

## Using the Application

The application contains two main pages selectable using the sidebar navigation.

### Intent Classifier Page

1. Enter a complaint narrative into the text box  
2. Click the Analyze button  
3. View the predicted intent category and confidence score  
4. View the assigned topic cluster  
5. Review similar complaints from the same cluster  
6. View top keywords defining the cluster  

This page demonstrates supervised classification and unsupervised topic discovery.

### Cluster Explorer Page

1. Select a cluster number from the dropdown  
2. View the number of complaints in the cluster  
3. Review top keywords defining the cluster  
4. Read representative complaint examples  

This page helps users understand the structure of the complaint data and the themes learned by the unsupervised model.

## Example Input

I found several accounts on my credit report that I never opened. I believe I am a victim of identity theft and the credit bureaus refuse to remove the fraudulent information.

The expected result is a prediction of credit reporting with high confidence assignment to an identity theft related cluster and display of similar complaints.

## Troubleshooting

If the application fails to start ensure that the virtual environment is activated and all dependencies are installed.

If models are missing rerun the supervised and unsupervised training steps.

If the dataset is not found verify the file path and name in the data raw directory.

## Conclusion

This application provides an end to end demonstration of customer support intent classification and topic discovery. By following the steps in this guide users can train the models launch the application and interactively explore customer complaint data.
