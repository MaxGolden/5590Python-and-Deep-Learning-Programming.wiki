# Welcome to Hongkun Jin & Josiah Conely Wiki <b>Deep Learning ICP2<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14
Name: Josiah Conely / ClassID: 09
---
## DeepLearning_Lesson1: Basics in Keras <br>
Lesson Overview:<br>
In this lesson, we are going to discuss Neural Network, Backpropagation, Activation Function, Linear Regression, Cost/Loss Functions, Gradient Descent (Optimization Algorithm) and Learning Rate. <br>
Use Case Description: Image Classification on hand written digits <br><br>

* Code Link:  🔗  [Deep Learning ICP2 Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/DL_ICP2/Source)

* YouTube Link:  <br><br>

## 1. using the history object in the source code, plot the loss and accuracy for both training data and validation data. (try to analyze if the model had the overfitting or not?): <br>

* Plot the loss for training data and validation data.<br>
Python Code:
```python
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```
And the result: (I changed the epoch to 10, try to showing the overfitting)

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/loss1.png)


#### From the image above, we can see that after epoch 5 the loss of test dataset became bigger even the loss the training dataset is kept going lower. So, the model was getting overfitting after epoch 5. <br>

* Plot the accuracy for training data and validation data <br>
Python code:

```python
plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('model acc')
plt.ylabel('acc')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```
The result:

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/acc1.png)

#### Same thing like the loss plot, after epoch 5, the accuracy became lower. So, the model had the overfitting after epoch 5.


## 2. plot one of the images in the test data, and then do inferencing to check what is the prediction of the fitted model on that single image in the test data <br>

* Plot the image of a test data

Code:
```python
plt.imshow(test_images[30, :, :], cmap='gray')
plt.title('Ground Truth : {}'.format(test_labels[30]))
plt.show()
```

The result:

![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/label1.png)

* Prediction of the fitted model on that single image in the test data.

Code:
```python
predict_test = model.predict_classes(test_data[[30], :])
print("The prediction of the 30th in the test dataset is: ", predict_test)
```
And the result:

![4](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/3.png)

#### We can see the prediction is the same as the label for that test image, which is good thing.

## 3. We had used 2 hidden layers and `relu` activation. Try to change the number of hidden layers and the activation to `tanh` or `sigmoid` and see what happens

### In this question, I added one more layer and the activation is `sigmoid`

The code:
```python
model.add(Dense(128, activation='sigmoid'))
```

And the result:

![5](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/after3.png)

In order to compare the performance, I also run the code before the layer added. And the loss and accuracy are:

![6](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP2/Documentation/before3.png)

#### So, based on the results, the loss and accuracy before layer adding are `Loss = 0.085, accuracy = 0.9808` and the loss and accuracy after layer adding are `Loss = 0.079, accuracy = 0.9835`. The performance is getting worse a little, in my opinion, more layer may overfitting the dataset and cause the loss increase and accuracy decrease.


### References
> 1. https://www.youtube.com/watch?v=yX8KuPZCAMo

---
## Thank you

`Edited by Hongkun Jin (Max)`