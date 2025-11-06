#-------------------------------------------------------------------------
# AUTHOR: Brian Nguyen
# FILENAME: perceptron.py
# SPECIFICATION: Uses Perceptron and MLPClassifier for classification of optically recognized handwritten digits.
# FOR: CS 4210- Assignment #3
# TIME SPENT: 4 days
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#importing some Python libraries
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier #pip install scikit-learn==0.18.rc2 if needed
import numpy as np
import pandas as pd

n = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
r = [True, False]

df = pd.read_csv('optdigits.tra', sep=',', header=None) #reading the data by using Pandas library

X_training = np.array(df.values)[:,:64] #getting the first 64 fields to form the feature data for training
y_training = np.array(df.values)[:,-1]  #getting the last field to form the class label for training

df = pd.read_csv('optdigits.tes', sep=',', header=None) #reading the data by using Pandas library

X_test = np.array(df.values)[:,:64]    #getting the first 64 fields to form the feature data for test
y_test = np.array(df.values)[:,-1]     #getting the last field to form the class label for test

#Learning rates
#Iterate over the values of n and r defined above
perceptronlistedAccuracy = 0.0
MLPClassifierListedAccuracy = 0.0
for i in range(len(n)): #iterates over n

    for j in range(len(r)) : #iterates over r

        #iterates over both algorithms
        #-->add your Python code here

        for k in [Perceptron, MLPClassifier]: #iterates over the algorithms

            #Create a Neural Network classifier
            if k == Perceptron:
                clf = Perceptron(eta0=n[i], shuffle=r[j], max_iter = 1000)    #use those hyperparameters: eta0 = learning rate, shuffle = shuffle the training data, max_iter=1000
            else:
                clf = MLPClassifier(activation='logistic', learning_rate_init=n[i], hidden_layer_sizes=(25,1), shuffle=r[j], max_iter=1000) #use those hyperparameters: activation='logistic', learning_rate_init = learning rate,
            #                          hidden_layer_sizes = number of neurons in the ith hidden layer - use 1 hidden layer with 25 neurons,
            #                          shuffle = shuffle the training data, max_iter=1000
            #-->add your Python code here

            #Fit the Neural Network to the training data
            clf.fit(X_training, y_training)

            accuracy = 0.0

            #make the classifier prediction for each test sample and start computing its accuracy
            #hint: to iterate over two collections simultaneously with zip() Example:
            #for (x_testSample, y_testSample) in zip(X_test, y_test):
            #to make a prediction do: clf.predict([x_testSample])
            for (x_testSample, y_testSample) in zip(X_test, y_test):
                accuracyTest = clf.predict([x_testSample])
            #check the accuracy of the classifier
                if accuracyTest == y_testSample:
                    accuracy += 1.0
            #Get the true accuracy
            accuracy = accuracy / len(y_test)
            

            #check if the calculated accuracy is higher than the previously one calculated for each classifier. If so, update the highest accuracy
            #and print it together with the network hyperparameters
            #Example: "Highest Perceptron accuracy so far: 0.88, Parameters: learning rate=0.01, shuffle=True"
            #Example: "Highest MLP accuracy so far: 0.90, Parameters: learning rate=0.02, shuffle=False"

            #Only print when there is a new highest accuracy for either Perceptron or MLPClassifier
            if k == Perceptron:
                if perceptronlistedAccuracy < accuracy:
                    perceptronlistedAccuracy = accuracy
                    print(f"Highest Perceptron accuracy so far: {perceptronlistedAccuracy} , Parameters: learning rate={n[i]},  shuffle={r[j]}")
            else:
                if MLPClassifierListedAccuracy < accuracy:
                    MLPClassifierListedAccuracy = accuracy
                    print(f"Highest MLP accuracy so far: {MLPClassifierListedAccuracy} , Parameters: learning rate={n[i]},  shuffle={r[j]}")











