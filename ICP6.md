# Welcome to Hongkun Jin Wiki <b>ICP6<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## Python_Lesson4: Python Programming:
Lesson Overview:<br>
In this lesson, we will focus on regression and clustering techniques.<br>
a. Exploratory Data Analysis<br>
b. Regression Techniques<br>
    - Linear Regression<br>
    - Multiple Regression<br>
    - Ridge Regression<br><br>


* Code Link:  🔗  [ICP6_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP6/Source)

* YouTube Link:  <br><br>


## 1. Implementing Naïve Bayes method using scikit-learn library<br>
> Use iris dataset available in https://umkc.box.com/s/pm3cebmhxpnczi6h87k2lwwiwdvtxyk8<br>
> Use cross validation to create training and testing part <br>
> Evaluate the model on testing part<br>

### 1) Delete all the anomaly data for the GarageArea field(for the same data set in the use case: House Prices).<br>
>  for this task you need to plot GaurageArea field and SalePrice in scatter plot, then check which numbers are anomaly. 

```python
plt.scatter(x=train['GarageArea'], y=np.log(train.SalePrice))
plt.ylabel('Sale Price')
plt.xlabel('Above grade (ground) living area square feet')
plt.show()
```
#### The code is for ploting Gaurage Area field and SalePrice. And the result showed like this:

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP6/Documentation/icp6_1-1.png)

#### We can see that There are a few outliers. Outliers can affect a regression model by pulling our estimated regression line further away from the true population regression line. So, I will remove those observations from the dataset.

```python
train = train[train['GarageArea'] < 1200]
```
#### Based on the picture, I removed the outliers by norrowing down the `GarageArea` range and it works.

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP6/Documentation/icp6_1_2.png)

#### This is the picture after removing the outliers. And I will show the performance I got: <br><br> `R2 is: 0.8861361331113486` <br> `RMSE is:  0.018178927911049643`<br><br><br>
## 2. Create Multiple Regression for the dataset at the source code <br>
> Evaluate the model using RMSE and R2 score..<br>
> https://umkc.box.com/s/2da27yz1gc1txm8x3o7z88btw4jvz6sz <br>
> ** You need to convert the categorical feature to the numeric using the provided code in the slide <br>
> ** You need to do the same with the Null values (missing data) in the data set <br>

### 1) Load data
```python
dataset = pd.read_csv('weatherHistory.csv')
dataset.columns = [c.replace(' ', '_') for c in dataset.columns]
```
#### I also changed the column names with replacing the `space` to `_`.

### 2) Check `categoricals`

```python
categoricals = dataset.select_dtypes(exclude=[np.number])
print(categoricals.describe())
```

#### The `categoricals`:
```python
              Summary Precip_Type                      Daily_Summary
count           96453       95936                              96453
unique             27           2                                214
top     Partly Cloudy        rain  Mostly cloudy throughout the day.
freq            31733       85224                              20085
```

#### Convert the categorical feature to the numeric.

```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
dataset['enc_Summary'] = le.fit_transform(dataset['Summary'].astype('str'))
dataset['enc_Daily_Summary'] = le.fit_transform(dataset['Daily_Summary'].astype('str'))
dataset['enc_Precip_Type'] = le.fit_transform(dataset['Precip_Type'].astype('str'))
```

### 3) Dealing with Null values (missing data)
```python
nulls = pd.DataFrame(dataset.isnull().sum().sort_values(ascending=False)[:25])
nulls.columns = ['Null Count']
nulls.index.name = 'Feature'
print(nulls)
```
#### And the result:

```python
                          Null Count
Feature                             
Precip_Type                      517
Daily_Summary                      0
Pressure_(millibars)               0
Loud_Cover                         0
Visibility_(km)                    0
Wind_Bearing_(degrees)             0
Wind_Speed_(km/h)                  0
Humidity                           0
Apparent_Temperature_(C)           0
Temperature_(C)                    0
Summary                            0
```
#### Only the column `Precip_Type` has the `NAN` value, but the when I caaculate the correlation like this:<br>Code:
```python
numeric_features = dataset.select_dtypes(include=[np.number])
corr = numeric_features.corr()
print(corr['Temperature_(C)'].sort_values(ascending=False)[:5], '\n')
print(corr['Temperature_(C)'].sort_values(ascending=False)[-5:])
```
#### And the result:
```python
Temperature_(C)           1.000000
enc_Daily_Summary         0.438879
Visibility_(km)           0.392847
enc_Summary               0.146658
Wind_Bearing_(degrees)    0.029988

Wind_Speed_(km/h)       0.008957
Pressure_(millibars)   -0.005447
enc_Precip_Type        -0.542245
Humidity               -0.632255
Loud_Cover                   NaN
```
#### Based on the correlation form, the `enc_Precip_Type` (tansformed by `Precip_Type`) should be droped. So, do not need to solve the Null value problem for this dataset.

### 4) Create multipleRegression model

```python
dataset = dataset.drop(['Pressure_(millibars)', 'enc_Precip_Type', 'Loud_Cover'], axis=1)
# build a linear regression model
dataset = dataset.select_dtypes(include=[np.number])
dataset = dataset.rename(columns=lambda x: x.replace('Temperature_(C)', 'Temperature'))
dataset['nplog'] = np.log(dataset.Temperature)

y = np.log(dataset.Temperature)
x = dataset.drop(['Temperature', 'nplog'], axis=1)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=.33)
from sklearn import linear_model
lr1 = linear_model.LinearRegression()
model = lr1.fit(X_train, y_train)
```

#### The features I used are `Daily_Summary`, `Visibility_(km)`, `Summary`, `Wind_Bearing_(degrees)`, `Wind_Speed_(km/h)`.<br> Then I added the `Humidity` to improve the performance for the model. Six features, totally.

### 5) Performance

```python
print('r2 is: ', model.score(X_test, y_test))
prediction = model.predict(X_test)
from sklearn.metrics import mean_squared_error
print('rmse: ', mean_squared_error(y_test, prediction))
```
#### And the result: <br><br>
`r2 is:  0.3513926662156439`<br>
`rmse:  0.38813094107580287`<br>


#### The plots for prediction situation.

![4](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP6/Documentation/icp6_2.png)


### References
> 1. https://www.dataquest.io/blog/kaggle-getting-started/

---
## Thank you

`Edited by Hongkun Jin (Max)`