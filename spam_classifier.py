import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math

spam_words=["free", "click", "money", "win", "promotion", "immediate", "$"]
def extract_features(text):
    text = text.lower()
    return [1 if word in text else 0 for word in spam_words]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

read=pd.read_csv("emails.csv")

x_train=np.array([extract_features(text) for text in read["text"]])
y_train=read["spam"].values

def compute_cost(X,y,w,b):
    m=X.shape[0]
    cost=0
    for i in range(m):
        z_i=np.dot(w,X[i])+b
        fwbx=sigmoid(z_i)
        cost+= -y[i]*np.log(fwbx)-(1-y[i])*(np.log(1-fwbx))
    return cost/m

def compute_gradient(X,y,w,b):
    m,n=X.shape
    dj_dw=np.zeros((n,))
    dj_db=0

    for i in range(m):
        fwbi=sigmoid(np.dot(w,X[i])+b)
        err=fwbi-y[i]
        for j in range(n):
            dj_dw[j]+=err*X[i,j]
        dj_db+=err
    return dj_dw/m,dj_db/m

def gradient_descent(X,y,w_in,b_in,alpha,num_iters):
    j_history=[]
    w=w_in
    b=b_in
    for i in range(num_iters):
        dj_dw,dj_db=compute_gradient(X,y,w,b)
        w=w-alpha*dj_dw
        b=b-alpha*dj_db

        if i<100000:
            j_history.append(compute_cost(X,y,w,b))
        if i%math.ceil(num_iters/10)==0:
            print(f"iterations {i:4d}: cost {j_history[-1]}")
    return w,b,j_history
    
w=np.zeros(len(spam_words))
b=0
alpha=1
num_iters=1000

w_final,b_final,j_hist=gradient_descent(x_train,y_train,w,b,alpha,num_iters)

def predict(X,w,b):
    #X=atleast_2d(X)
    m=X.shape[0]
    predictions=np.zeros(m)
    for i in range(m):
        result=sigmoid(np.dot(w,X[i])+b)
        predictions[i]=1 if result>=0.5 else 0
    return predictions    

test = np.array(extract_features("get free money click here now win prize")).reshape(1,-1)
print(predict(test, w_final, b_final))

test2 = np.array(extract_features("hi can we schedule a meeting tomorrow")).reshape(1,-1)
print(predict(test2, w_final, b_final))

plt.plot(j_hist)
plt.xlabel("itertions")
plt.ylabel("cost")
plt.title("COst vs Iterations- spam classifier")
plt.show

preds=predict(x_train,w_final,b_final)
accuracy=np.mean(preds==y_train)*100
print(f"Accuracy: {accuracy}")