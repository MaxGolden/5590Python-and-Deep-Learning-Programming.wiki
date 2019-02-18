# Welcome to Hongkun Jin Wiki <b>ICP4<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## Python_Lesson4: Python Programming:
Lesson Overview:<br>
In this lesson we will introduce classification.<br>
b. Classification algorithm<br>
c. Scikit learn<br>
d. Advanced concept related to machine learning algorithm like overfitting, underfitting, cross validation, evaluation for clustering methods<br>


* Code Link:  🔗  [ICP4_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP4/Source)

* YouTube Link: https://youtu.be/TRPGutDweH8<br><br>


## 1. Implementing Naïve Bayes method using scikit-learn library<br>
> Use iris dataset available in https://umkc.box.com/s/pm3cebmhxpnczi6h87k2lwwiwdvtxyk8<br>
> Use cross validation to create training and testing part <br>
> Evaluate the model on testing part<br>

### 1) Use iris dataset available in https://umkc.box.com/s/pm3cebmhxpnczi6h87k2lwwiwdvtxyk8
```python
# from sklearn import datasets
# irisdatasets = datasets.load_iris()
# # print(irisdatasets)
# x = irisdatasets.data
# y = irisdatasets.target

# Another way to load iris data set
iris = pd.read_csv('iris.csv')
x = iris[['sepal length', 'sepal width', 'petal length', 'petal width']]
y = iris['class']
```
#### From the code, there are two ways that could load `iris` dataset. The first one is that `from sklearn import datasets` and the it has the dataset `iris`. The second way is that I used the link above to download the `iris` dataset and load the dataset in Python. Then, set `x` and `y` for preparing the training.

### 2) Use cross validation to create training and testing part
```python
from sklearn.model_selection import train_test_split
# Use cross validation to create training and testing part
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.4, random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)
```
#### I imported the `train_test_split` from `sklearn.model_selection` to do the cross validation, and set test size is 0.4, which means that the training data size is 0.6 of all. I also print the data shape.

### 3) Evaluate the model on testing part

```python
clf = GaussianNB()
clf.fit(X_train, y_train)

# Evaluate the model on testing part
print('Accuracy of Naive Bayes GaussianNB on test set: {:.2f}'.format(clf.score(X_test, y_test)))
```
#### Based on the question requirement, I used Naive bayes to train the `iris` data, and evaluate the model on testing dataset. The results are as below:

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP4/Documentation/icp4_1.1.png)


## 2. Implement linear SVM method using scikit library<br>
> Use the same dataset above<br>

### 1) Load data
#### I used the same method(second one) to load `iris` data like what I mentioned above
```python
# Use the same dataset above
iris = pd.read_csv('iris.csv')
x = iris[['sepal length', 'sepal width', 'petal length', 'petal width']]
y = iris['class']
```
#### And same cross validation process
```python
# Use cross validation to create training and testing part
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.4, random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)
```
### 2) Us linear SVM from scikit
```python
from sklearn.svm import LinearSVC
# Implement linear SVM method using scikit library
svm = LinearSVC(random_state=0, tol=1e-5)
svm.fit(X_train, y_train)
```
#### I import the `LinearSVC` from sklearn.svm to train the dataset.

### 3) Which algorithm you got better accuracy? Can you justify why?<br>
The accuracy I got for linear svm is:

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP4/Documentation/ICP4_2.png)

#### So, compare the result with the Naive Bayes in the first question, the `Naive Bayes` got better accuracy.<br> The reason is pretty simple and obvious. Becasuse aive Bayes is stronger for snippets than for longer documents. And Naive Bayes is better than SVM/logistic regression (LR) with few training cases.<br>In iris data set, based on my training dataset(60% of all data), which only has 90 cases. So, that is why the Naive Bayes had better performance than the SVM due to few training cases.<br>

## 3. use the SVM with RBF kernel on the same dataset. How the result changed?<br>

#### Dataset loading and cross validation process are all the same as above

### Use the SVM with RBF kernel
```python
svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)
print('Accuracy of SVM classifier on training set: {:.2f}'.format(svm.score(X_train, y_train)))
# test data set acc
print('Accuracy of SVM classifier on test set: {:.2f}'.format(svm.score(X_test, y_test)))
```

### How the result changed?

#### The result:
![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP4/Documentation/ICP4_3.png)

#### The performance is getting better than normal SVM, based on my test, the accuracy with RBF kernel is 0.03 (0.92->0.95) percent higher than linear SVM.<br>

### References
> 1. https://www.analyticsvidhya.com/blog/2017/09/common-machine-learning-algorithms/

---
## Thank you

`Edited by Hongkun Jin (Max)`