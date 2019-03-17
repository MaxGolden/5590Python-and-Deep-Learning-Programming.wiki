# Welcome to Hongkun Jin Wiki <b>Deep Learning ICP1<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## DeepLearning_Lesson1: Basics in Keras <br>
Lesson Overview:<br>
In this lesson, we are going to have an introduction to Deep Learning programming on Keras. Before to that, we will introduce some of the applications of the Deep Learning in the area of vision and NLP. <br>
Use Case Description: Predicting the diabetes disease <br>
Programming elements:Keras Basics <br>
* Code Link:  🔗  [Deep Learning ICP1 Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/DL_ICP1/Source)

* YouTube Link:  <br><br>

## 1. Use the use case in the class: <br>

### a.Add more Dense layer to the existing code and check how the accuracy changes.<br>

* Run the use case with only adding the accuracy:

The result:
```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
dense_1 (Dense)              (None, 20)                180       
_________________________________________________________________
dense_2 (Dense)              (None, 1)                 21        
=================================================================
Total params: 201
Trainable params: 201
Non-trainable params: 0
_________________________________________________________________
None
The loss is:  0.6976301570733389
The accuracy is:  0.6666666666666666

Process finished with exit code 0
```
We can see that the loss is around `0.6976` and the accuracy is around `0.6667`.


* Add one more Dense layer:<br>
Code:

```python
my_first_nn.add(Dense(20, input_dim=8, activation='relu'))
```
The hidden layer here is same as the first dense layer in the code of use case, and see what happens:<br>

The result:

```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
dense_1 (Dense)              (None, 20)                180       
_________________________________________________________________
dense_2 (Dense)              (None, 20)                420       
_________________________________________________________________
dense_3 (Dense)              (None, 1)                 21        
=================================================================
Total params: 621
Trainable params: 621
Non-trainable params: 0
_________________________________________________________________
None
The loss is:  0.6419733663400015
The accuracy is:  0.7083333333333334

Process finished with exit code 0
```
And the loss is changed to `0.64197` and accuracy is around `0.7083`. <br><br><br>


## 2. Change the data source to Breast Cancer dataset * available in the source folder and make the required changes <br>

> Breast Cancer dataset is designated to predict if a patient has Malignant (M) or Benign = Bcancer

* Read dataset and preset

Code:
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers.core import Dense, Activation

dataset = pd.read_csv('Breas Cancer.csv')
x = dataset1 = dataset.iloc[:, [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,31]]
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
dataset['enc_diagnosis'] = le.fit_transform(dataset['diagnosis'].astype('str'))
y = dataset['enc_diagnosis']

X_train, X_test, Y_train, Y_test = train_test_split(x, y,
                                                    test_size=0.25, random_state=87)
```
#### Based on the code from above, I used `Pandas` to read .csv dataset of the `breas cancer`, and then deal with the Null value, there were 33 columns which includes target, id, features and one column of null value. So, I select the columns of 2 to 31 as features, and target column as the label. <br> Then transformed the string values in the label data to numeric by using `LabelEncoder`. <br> After the dataset split, the dataset is ready for training and testing.

* Training and testing
Code:

```python
np.random.seed(155)
my_first_nn = Sequential()  # create model
my_first_nn.add(Dense(30, input_dim=29, activation='relu'))  # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid'))  # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=["accuracy"])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100, verbose=0, initial_epoch=0)

print(my_first_nn.summary())
loss, ac = my_first_nn.evaluate(X_test, Y_test, verbose=0)
print("The loss is: ", loss)
print("The accuracy is: ", ac)
```

#### Same as question 1, we get the loss and accuracy:

The result:
```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
dense_1 (Dense)              (None, 30)                900       
_________________________________________________________________
dense_2 (Dense)              (None, 1)                 31        
=================================================================
Total params: 931
Trainable params: 931
Non-trainable params: 0
_________________________________________________________________
None
The loss is:  0.31917357736534174
The accuracy is:  0.9160839169175474
```

#### The loss I got here is `0.3192` and accuracy `0.9161`. <br><br><br>


### References
> 1. https://www.youtube.com/watch?v=yX8KuPZCAMo
> 2. https://www.linkedin.com/pulse/list-useful-links-videos-slides-articles-deep-farshid-pirahansiah?articleId=6274891035365732352#comments-6274891035365732352&trk=prof-post 

---
## Thank you

`Edited by Hongkun Jin (Max)`