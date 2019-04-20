# Welcome to Hongkun Jin & Josiah Conely Wiki <b>Deep Learning ICP4<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14
Name: Josiah Conely / ClassID: 09
---
## DeepLearning_Lesson4: Image Classification with CNN <br>
Lesson Overview: In this lesson, we are going to discuss Image classification with CNN.<br>

* Code Link:  🔗  [Deep Learning ICP4 Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/DL_ICP4/Source)

* YouTube Link:  <br><br>

## 1. Follow the instruction below and then report how the performance changed. (apply all at once) <br>
> Convolutional input layer, 32 feature maps with a size of 3×3 and a rectifier activation function.<br>
> Dropout layer at 20%.<br>
> Convolutional layer, 32 feature maps with a size of 3×3 and a rectifier activation function.<br>
> Max Pool layer with size 2×2.<br>
> Convolutional layer, 64 feature maps with a size of 3×3 and a rectifier activation function.<br>
> Dropout layer at 20%.<br>
> ... <br>


* The result of new model:<br>
```
50000/50000 [==============================] - 15s 298us/step - loss: 0.3924 - acc: 0.8599 - val_loss: 0.6438 - val_acc: 0.7862
Accuracy: 78.62%

Process finished with exit code 0
```
* the result of the original model from source code:

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/epch25_DL3.png)

#### So, we can see that the new model has a higher performance than the model from the source code.

### I also drew the plots of loss and accuracy of these two models for comparison.

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/acc_compare.png)

<br>

![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/loss_compare.png)


#### From the images above, which also showed the new model has better performance and lower loss and higher accuracy.

## 2. Visualize the graph and loss with TensorBoard
Code:
```python
tensorboard = TensorBoard(log_dir='./logs', histogram_freq=0,
                          write_graph=True, write_images=False)

hist = model.fit(X_train, y_train,
                 validation_data=(X_test, y_test),
                 epochs=epochs,
                 batch_size=32,
                 callbacks=[tensorboard])
```

* Screenshots of the model tensorboard

![4](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/acc_loss.png)
<br>
![5](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/val_acc_loss.png)


## 3. predict the first 4 images of the test data. Then, print the actual label for those 4 images (label means the probability associated with them) to check if the model predicted correctly or not <br>

Code:
```python
ResultsList = loaded_model.predict_on_batch(X_test[0:4])
print(ResultsList)
print(y_test[0:4])
```

* result

![6](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP4/Documentation/vectors.png)


##### From the result, we can see that the model predict 3 of 4 correctly, only the second one is the wrong prediction. Cause we only have almost 80 percent accuracy, not 100%.

### References
> 1. http://www.wildml.com/2015/12/implementing-a-cnn-for-text-classification-in-tensorflow/
> 2. https://towardsdatascience.com/a-walkthrough-of-convolutional-neural-network-7f474f91d7bd
> 3. http://cs231n.github.io/convolutional-networks/
> 4. https://www.youtube.com/watch?v=AgkfIQ4IGaM
> 5. https://adeshpande3.github.io/adeshpande3.github.io/A-Beginner's-Guide-To-Understanding-Convolutional-Neural-Networks/
> 6. https://www.youtube.com/watch?v=YRhxdVk_sIs

---
## Thank you

`Edited by Hongkun Jin (Max)`