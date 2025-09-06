#Readme file for the BioInformatics Project

CSE 600: Introduction to BioInformatics

Authors: Lakshminath Reddy Alamuru(367982169) and Aditya Ghadge ()


Introduction

The main goal of our project is to make and test deep learning models that can tell if a certain T-cell receptor (TCR) binds to a certain epitope. We will try out different ways of using embeddings to show the sequence data and different model setups to do this well.

We also want to make sure that our model works well in a variety of situations, so we'll test it with different ways of splitting the data, such as random splits, TCR-exclusive splits (where new TCRs are in the test set), and epitope-exclusive splits (where new epitopes are in the test set). This will help us figure out how well the model works with data it hasn't seen before.


we have experimented with two models:

1. Base TCR Bert Model

The TCR-BERT model is a transformer-based language model for TCR sequences to capture the underlying biological patterns and semantics relevant to immune recognition. By tokenizing amino acid sequences and learning contextual embeddings, it enables more accurate prediction of TCR-epitope interactions using deep learning techniques


2. TCR-Bert cross attention Model.

Bi-directional cross-attention is used in conjunction with per-token embeddings from TCR-BERT. The idea is that the TCR searches the epitope and the epitope queries the TCR, potentially capturing complex sequence interactions.


Project Setup

Dataset 

We used TCREpitopePairs.csv file which is collected from IEDB and VDJdb databases

Then generated the embedding files. 

Data Split

There are 3 kinds of splits. Mentioned below in detail

Random Split: Train-test split done randomly.
TCR Split: Test TCRs never appear in training.
EPI Split: Test epitopes never appear in training.


Performance Metrics 
we have evaluated the model with Accuracy, Precision, Recall, F1-Score, and AUC over 10 runs.

For Base TCR-Bert Model:

Results
Final Results Table Over 10 Runs (TCR and EPI Splits):
    Split  Precision    Recall  F1-Score  Accuracy       AUC
0     tcr   0.776517  0.618007  0.687847  0.720885  0.801099
1     epi   0.723568  0.568599  0.636393  0.675350  0.738049
2  random   0.781248  0.607554  0.683331  0.718705  0.800070


For Cross-Attention TCR-BERT Model

Final Results Table Over 10 Runs (TCR and EPI Splits):
    Split  Max_Length  Precision    Recall  F1-Score  Accuracy       AUC
0     tcr           3   0.497942  1.000000  0.664835  0.497942  0.469979
1     epi           3   0.845411  0.014678  0.028854  0.505997  0.503544
2  random           3   0.882669  0.098156  0.169806  0.535969  0.560178




Folder Structure[TCR_Project_Lakshminath_367982169]
Base_TCR_Bert.py
Cross_Attention_TCR_Bert.py
run.sh
BindingAffinityPrediction/TCREpitopePairs.csv
environment.yml



SetUp

Conda Environment
Create and activate the conda environment:

conda env create -f environment.yml
conda activate environment

Ensure that all dependencies are installed properly
