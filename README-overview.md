# Customer Support Intent Categorizer

## CS410 Text Information Systems Final Project

## Project Overview

Customer support teams receive large volumes of free text messages describing many types of issues such as billing disputes identity theft debt collection harassment or payment problems. Manually reading and categorizing these messages is time consuming inconsistent and difficult to scale.

This project implements a customer support intent categorization system that combines supervised classification and unsupervised clustering to automatically analyze and organize customer complaints. Using consumer complaint data from the United States Consumer Financial Protection Bureau the system classifies incoming complaints into known intent categories while also discovering latent topics that may represent emerging or previously unseen issues.

The project demonstrates core concepts from information retrieval and text mining including text preprocessing feature extraction supervised learning unsupervised topic discovery and interactive exploration through a web based interface.

## Key Features

1. Supervised intent classification using TF IDF and Logistic Regression  
2. Unsupervised topic discovery using TF IDF dimensionality reduction and KMeans clustering  
3. Quantitative evaluation with precision recall F1 score confusion matrix and silhouette score  
4. Interactive Streamlit web application for live classification and topic exploration  
5. Cluster explorer to inspect discovered topics and representative complaints  
6. Confidence scores for supervised predictions  
7. Real world dataset with approximately fifty six thousand customer complaints  

## Dataset

### Source

United States Consumer Financial Protection Bureau Consumer Complaints

### Time Range Used

Three months of complaint data

### Final Dataset Size

Approximately fifty six thousand complaints with narrative text

### Key Fields Used

Consumer complaint narrative which is the free text complaint description  
Product which is the product category used as the supervised intent label  

Complaints without narrative text were removed during preprocessing.

## Project Structure

The root project directory contains data models source code the application file requirements and documentation.

The data directory contains raw complaint data and processed cleaned data.

The models directory contains all trained vectorizers classifiers and clustering models.

The source directory contains the Python modules used for data loading preprocessing training evaluation and utilities.

The Streamlit application is implemented in a single application file.

## Methodology

### Text Preprocessing

Text preprocessing is performed once during data loading and reused throughout the pipeline. This avoids repeated expensive preprocessing during model training and evaluation.

Preprocessing steps include lowercasing URL removal punctuation removal and whitespace normalization. The cleaned text is stored as a new column named text clean in the processed dataset.

### Feature Extraction

Two feature extraction pipelines are used.

For supervised learning TF IDF vectorization is applied using unigrams and bigrams with a maximum vocabulary size of twenty thousand features.

For unsupervised learning TF IDF vectorization is followed by dimensionality reduction using truncated singular value decomposition and clustering.

### Supervised Classification

A Logistic Regression classifier is trained to predict complaint intent based on the Product label.

Logistic Regression is chosen because it provides strong baseline performance for text classification is interpretable and trains efficiently on large sparse feature spaces.

Evaluation metrics include accuracy precision recall F1 score and confusion matrix.

The model achieves approximately eighty three percent accuracy with a weighted F1 score around zero point eight four. Performance is strongest for major complaint categories such as credit reporting debt collection credit cards and checking or savings accounts.

### Unsupervised Topic Discovery

Unsupervised clustering is performed using TF IDF feature vectors dimensionality reduction with truncated singular value decomposition and KMeans clustering into twelve clusters.

Cluster quality is evaluated using the silhouette score which is approximately zero point one two. This indicates meaningful structure in noisy text data.

The discovered clusters correspond to coherent complaint themes including identity theft and fraud credit report disputes debt collection harassment digital payment disputes and unauthorized bank transactions.

## Evaluation and Analysis

An evaluation script produces supervised label distributions cluster size distributions top TF IDF terms per cluster cross tabulation between supervised labels and unsupervised clusters and representative complaint examples from each cluster.

This allows both quantitative and qualitative analysis of model performance and alignment between supervised and unsupervised approaches.

## Streamlit Web Application

An interactive Streamlit application allows users to explore the system in real time.

Features include entering a complaint text predicting an intent category with a confidence score assigning the complaint to a discovered topic cluster retrieving similar complaints from the same cluster exploring clusters through a dedicated cluster explorer page and viewing top keywords defining each cluster.

## Example Demo Input

I found several accounts on my credit report that I never opened. I believe I am a victim of identity theft and the credit bureaus refuse to remove the fraudulent information.

The expected output is a predicted intent of credit reporting with high confidence assignment to an identity theft related cluster and display of similar complaints from the same cluster.

## Project Contributions

This project demonstrates practical application of information retrieval and text mining techniques integration of supervised and unsupervised learning handling of large text datasets quantitative and qualitative model evaluation and development of an interactive system for applied text analytics.

## Future Work

Possible extensions include topic modeling using advanced topic discovery methods model explainability using local explanation techniques active learning for labeling new intents real time ingestion of support tickets and integration with enterprise ticketing systems.

## Conclusion

This project builds a scalable interpretable and interactive customer support intent categorization system. By combining supervised classification with unsupervised topic discovery the system provides accurate routing for known issues and insight into emerging customer concerns. The approach is generalizable data driven and suitable for deployment in large customer support environments.
