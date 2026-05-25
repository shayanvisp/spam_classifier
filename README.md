# Spam Classifier Using Logistic Regression

This project implements logistic regression from scratch using Python and gradient descent.

## What is Does

Classifies 5728 real emails as spam or not spam using logistic regression implemented from scratch without any ML libraries.

## How it works

Each email is converted to a 7-feature vector based on presence of spam keywords. Gradient descent minimizes log loss over 1000 iterations to find optimal weights. Sigmoid function maps the output to a probability between 0 and 1.

## Features

* Manual cost function implementation
* Manual gradient computation
* Gradient descent optimization
* Classifies email based on spam or not

## Libraries Used

* numpy
* pandas
* matplotlib
* math

## What I Learned
* Adding more spam keywords directly increases accuracy without changing any other code — the feature vector size adapts automatically. 
* Logistic regression is identical to linear regression except sigmoid wraps the output to force it between 0 and 1, making it usable for binary classification

## Accuracy
* Accuracy: 82%
