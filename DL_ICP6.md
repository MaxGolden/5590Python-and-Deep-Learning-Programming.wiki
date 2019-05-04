# Welcome to Hongkun Jin & Josiah Conely Wiki <b>Deep Learning ICP6<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14
Name: Josiah Conely / ClassID: 09
---
## DeepLearning_Lesson6: Autoencoders <br>
Lesson Overview: In this lesson, we are going to discuss types and applications of Autoencoder. <br>

* Code Link:  🔗  [Deep Learning ICP5 Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/DL_ICP6/Source)

* YouTube Link:  <br><br>

## 1. Write the code to save the accuracy and plot the graph in TensorBoard

* Add a few lines code to complete tensorboard callbacks.
Code:
```python
tensorboard = TensorBoard(log_dir='./autoEn_new_logs', histogram_freq=0,
                          write_graph=True, write_images=False)


hist = autoencoder.fit(x_train, x_train,
                       epochs=50,
                       batch_size=128,
                       shuffle=True,
                       validation_data=(x_test, x_test))
```

##### And then type `tensorboard --logdir=<logs_path>` to run the tensorboard.

* The screenshots of accuracy and graph

##### Accuracy

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/tensor_acc.png)

##### Graph

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/tensor_graphs.png)


## 2. Write the code to save the loss then plot the loss in TensorBoard

* Same code as the question1 to complete the TensorBoard for the model.

##### The result of loss:

![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/tensor_loss.png)

## 3. Add one more hidden layer to the autoencoder

* The code for more layers
```python
# 4. add hidden layers
encoder_layer_h1 = Dense(4*encoding_dim, activation='relu')
encoder_layer_h2 = Dense(2*encoding_dim, activation='relu')
encoder_layer_h3 = Dense(encoding_dim, activation='relu')

decoded = Dense(784, activation='sigmoid')(encoder_layer_h3(encoder_layer_h2(encoder_layer_h1(encoded))))
autoencoder = Model(input_img, decoded)

encoder = Model(input_img, encoder_layer_h3(encoder_layer_h2(encoder_layer_h1(encoded))))
```

* Model Summary

```
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
input_1 (InputLayer)         (None, 784)               0         
_________________________________________________________________
dense_1 (Dense)              (None, 256)               200960    
_________________________________________________________________
dense_2 (Dense)              (None, 128)               32896     
_________________________________________________________________
dense_3 (Dense)              (None, 64)                8256      
_________________________________________________________________
dense_4 (Dense)              (None, 32)                2080      
_________________________________________________________________
dense_5 (Dense)              (None, 784)               25872     
=================================================================
Total params: 270,064
Trainable params: 270,064
Non-trainable params: 0
_________________________________________________________________
```

* In order to create a comparison, I will also add the question4 - `activity_regularizer` to the model and then compare with the model from source code.

## 4. Adding a sparsity constraint on the encoded representations using activity_regularizer
Code:
```python
encoded = Dense(8*encoding_dim, activation='relu', activity_regularizer=regularizers.l1(1e-7))(input_img)
```

* Results of model comparison will show on the question5 part.


## 5. visualize the reconstructed inputs and the decoded representations using Matplotlib
* Code for visualization:
```python
n = 10  # how many digits we will display
plt.figure(figsize=(18, 4))
for i in range(n):
    # display original
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # display encode
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(encoded_imgs[i].reshape(8, 4))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # display reconstruction
    ax = plt.subplot(3, n, i + 1 + 2*n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()
```

* visualization comparison between these two models( model from source code, we will call it as `model source`. And the model from more layers, activity_regularizer and batch size (128), we call it as `model new`)

##### Model Source

![4](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/ori.png)

##### Model NEW

![5](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/model_new.png)

##### After 50 epochs, they all have good performance based on the results. But from model new, we can see it has a little bit better on image reconstruction. Especially, the 8th images, the differences are obvious.


* Model loss

##### I saved two models and load again to compare their loss.
Code:
```python 
# Model Source
model_ori = open('autoEn_ori.pckl', 'wb')
pickle.dump(hist.history, model_ori)
model_ori.close()

# Model New
model_ori = open('autoEn_max.pckl', 'wb')
pickle.dump(hist, model_ori)
model_ori.close()

# Load Models
f = open('autoEn_ori.pckl', 'rb')
history1 = pickle.load(f)
f.close()
f1 = open('autoEn_max.pckl', 'rb')
history2 = pickle.load(f1)
f1.close()

# loss
plt.plot(history1['val_loss'])
plt.plot(history2['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['model_ori', 'model_max'], loc='upper left')
plt.show()
```

##### Results:
![5](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP6/Documentation/loss.png)

##### As we can see, the new model is much better than the model from source code after the parameter changed.


### References
> 1. http://www.wildml.com/2015/12/implementing-a-cnn-for-text-classification-in-tensorflow/
> 2. https://towardsdatascience.com/a-walkthrough-of-convolutional-neural-network-7f474f91d7bd

---
## Thank you

`Edited by Hongkun Jin (Max)`