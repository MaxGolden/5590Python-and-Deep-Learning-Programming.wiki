# Welcome to Hongkun Jin Wiki <b>Deep Learning ICP5<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14
Name: Josiah Conely / ClassID: 09
---
## DeepLearning_Lesson5: LSTM <br>
Lesson Overview: In this lesson, we are going to discuss types of ANNs and Recurrent Neural Network.<br>

* Code Link:  🔗  [Deep Learning ICP4 Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/DL_ICP5/Source)

* YouTube Link:  <br><br>

## 1. Save the model and use the saved model to predict on new text data 
> (ex, “A lot of good things are happening. We are respected again throughout the world, and that's a great thing.@realDonaldTrump”) <br>

* 1.1 Model Saving
I used the source code and add a few lines to save the model with 7 epochs.
Code:
```python
# serialize model to YAML
model_yaml = model.to_yaml()
with open("model_SA.yaml", "w") as yaml_file:
    yaml_file.write(model_yaml)
# serialize weights to HDF5
model.save_weights("model_SA.h5")

# save history:
model_ori = open('model_SA.pckl', 'wb')
pickle.dump(hist.history, model_ori)
model_ori.close()
```
##### From the code above, I saved the model as two file type: `yaml` and `HDF5`. Also the history of the model training.

* 1.2 Load model
Code:
```python
# load YAML and create model
yaml_file = open('model_SA.yaml', 'r')
loaded_model_yaml = yaml_file.read()
yaml_file.close()
loaded_model = model_from_yaml(loaded_model_yaml)
# load weights into new model
loaded_model.load_weights("model_SA.h5")
print("Loaded model from disk")
# predict data
loaded_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
```
##### Simple and easy to do.

* 1.3 Predict on new text data

##### String handling
Code:
```python
new_string = "A lot of good things are happening. We are respected again throughout the world, " \
             "and that's a great thing.@realDonaldTrump"
new_string = [[new_string]]
max_df = pd.DataFrame(new_string, index=range(0, 1, 1), columns=list('t'))
max_df['t'] = max_df['t'].apply(lambda x: x.lower())
max_df['t'] = max_df['t'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))

max_fatures = 2000
tokenizer = Tokenizer(num_words=max_fatures, split=' ')
tokenizer.fit_on_texts(max_df['t'].values)
X = tokenizer.texts_to_sequences(max_df['t'].values)
X = pad_sequences(X, maxlen=28)
```
##### built a pd.dataframe and use the `tokenizer` to vertorize, convert text into sequences

##### Predict the `X`
Code:
```python
print(loaded_model.predict(X))
```
##### Result:
```python
[[0.39370736 0.60629267]]
====== the input vector
[[ 0  0  0  0  0  0  0  0  0  1  3  4  5  6  2  7  8  2  9 10 11 12 13 14
  15  1 16 17]]
```
##### And we know that `0` means negative and `1` means positive. So with the result `[0.39370736 0.60629267]`, which has 60.6% confidence of positive for the text sentiment.


## 2. Apply GridSearchCV on the source code provided in the class

* GridSearchCV code adding
Code
```python
from sklearn.model_selection import GridSearchCV

model = KerasClassifier(build_fn=createmodel, verbose=0)
batch_size = [32, 64]
epochs = [1, 2]
param_grid = dict(batch_size=batch_size, epochs=epochs)

grid = GridSearchCV(estimator=model, param_grid=param_grid, n_jobs=1)
grid_result = grid.fit(X_train, Y_train)
# summarize results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
```
##### It took loog time to train the model, and result like this:

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP5/Documentation/dlICP5_q2.png)

##### The best option was `batch_size: 64` and `epochs: 2`, and the acc was 84.7%.


## 3. Apply the code on spam data set available in the source code (text classification on the spam.csv data set)

* Just change the dataset:
Code:
```python
data = pd.read_csv('spam.csv', encoding="ISO-8859-1")
# v1 class v2 content
data = data[['v1', 'v2']]
data['v2'] = data['v2'].apply(lambda x: x.lower())
data['v2'] = data['v2'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))
for idx, row in data.iterrows():
    row[0] = row[0].replace('rt', ' ')

max_fatures = 2000
tokenizer = Tokenizer(num_words=max_fatures, split=' ')
tokenizer.fit_on_texts(data['v2'].values)
X = tokenizer.texts_to_sequences(data['v2'].values)
X = pad_sequences(X)
```

##### And the result:
![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP5/Documentation/dlICP5_q3.png)

##### And the loss was 0.0904, acc was 0.9815, pretty good.

## BONUS: Visualize Loss and Accuracy on the Tensorboard

##### I add the `tensorboard` code into the source code:
```python
tensorboard = TensorBoard(log_dir='./SA_logs', histogram_freq=0,
                          write_graph=True, write_images=False)

batch_size = 32
hist = model.fit(X_train, Y_train,
                 epochs=7,
                 batch_size=batch_size,
                 verbose=2,
                 callbacks=[tensorboard])
```

* Type `tensorboard --logdir=<log_path>` into the terminal

##### Result screenshot:
![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/DL_ICP5/Documentation/acc_loss_bonus.png)


### References
> 1. https://medium.com/the-theory-of-everything/understanding-activation-functions-in-neural-networks-9491262884e0
> 2. https://towardsdatascience.com/lstm-by-example-using-tensorflow-feb0c1968537 
> 3. https://medium.com/@erikhallstrm/hello-world-rnn-83cd7105b767 
> 4. https://towardsdatascience.com/exploring-activation-functions-for-neural-networks-73498da59b02 
> 5. https://medium.com/lingvo-masino/introduction-to-recurrent-neural-network-d77a3fe2c56c 
> 6. http://colah.github.io/posts/2015-08-Understanding-LSTMs/ 
> 7. https://www.slideshare.net/ashraybhandare/deep-learning-cnn-and-rnn?qid=0f39b4da-a290-4e9e-9d31-ed21816598e3&v=&b=&from_search=27 
> 8. https://medium.freecodecamp.org/how-to-become-a-data-scientist-2d829fa33aba 
> 9. https://machinelearningmastery.com/truncated-backpropagation-through-time-in-keras/
> 10. https://stats.stackexchange.com/questions/270546/how-does-keras-embedding-layer-work
> 11. https://medium.com/explore-artificial-intelligence/an-introduction-to-recurrent-neural-networks-72c97bf0912
> 12. https://medium.com/datadriveninvestor/how-do-lstm-networks-solve-the-problem-of-vanishing-gradients-a6784971a577

---
## Thank you

`Edited by Hongkun Jin (Max)`