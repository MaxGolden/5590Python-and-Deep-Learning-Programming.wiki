# Welcome to Hongkun Jin & Josiah Conely Wiki <b>ICP5<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14 <br>
Name: Josiah Conely / ClassID: 09

---
## Python_Lesson5: Python Programming:
Lesson Overview:<br>
In this lesson we will introduce classification.<br>
a. Clustering<br>
b. Classification algorithm<br>
c. Scikit learn<br>
d. Advanced concept related to machine learning algorithm like overfitting, underfitting, cross validation, evaluation for clustering methods<br>


* Code Link:  🔗  [ICP5_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP5/Source)

* YouTube Link:


## 1. Find the correlation between Survived (target column) and Sex column. Do you think we should keep it?<br>

### 1) Correlation:
```python
Sex_corr = train_df[["Sex", "Survived"]].groupby(['Sex'], as_index=False).mean().sort_values(by='Survived', ascending=False)
```
![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/icp5_1.png)

#### We observe significant correlation `0.742038` (>0.5) among female and Survived <br> So, We decide to include this feature in our model.


## 2. Apply K means clustering in this data set College.csv in the source code <br>
> Statistics for a large number of US Colleges from the 1995 issue of US News and World Report.

### 1) Load data
```python
collage_df = pd.read_csv('College.csv', index_col=0)
x = collage_df.iloc[:, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
y = collage_df.iloc[:, [0]]
```

#### Based on the requirement, we used all the columns in the data set.

### 2) Scale data
```python
scaler = preprocessing.StandardScaler()
scaler.fit(x)
X_scaled_array = scaler.transform(x)
X_scaled = pd.DataFrame(X_scaled_array, columns=x.columns)
```
### 3) K means model
```python
nclusters = 2
seed = 0
km = KMeans(n_clusters=nclusters, random_state=seed)
km.fit(X_scaled)
# predict the cluster for each data point
y_cluster_kmeans = km.predict(X_scaled)
```

#### Trained the data set, and prepare for the silhouette score calculating.
## 3. Calculate the silhouette score for the above clustering

```python
from sklearn import metrics
score = metrics.silhouette_score(X_scaled, y_cluster_kmeans)
range_n_clusters = [2, 3, 4, 5, 6, 7, 8, 9, 10]
for n_clusters in range_n_clusters:

    # Initialize the clusterer with n_clusters value and a random generator
    # seed of 10 for reproducibility.
    clusterer = KMeans(n_clusters=n_clusters, random_state=10)
    cluster_labels = clusterer.fit_predict(X_scaled)

    # The silhouette_score gives the average value for all the samples.
    # This gives a perspective into the density and separation of the formed
    # clusters
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    print("For n_clusters =", n_clusters,
          "The average silhouette_score is :", silhouette_avg)
```
#### The result:

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/sili_score.png)
#### For silhouette score, we know The silhouette value is a measure of how similar an object is to its own cluster (cohesion) compared to other clusters (separation). The silhouette ranges from −1 to +1, where a high value indicates that the object is well matched to its own cluster and poorly matched to neighboring clusters.<br>From the screenshot of the result, the highest value is `0.249` when the cluster is 3.

## 4. Bonus point<br>
> In the provided code, we filled the null values in the Age column with the mean of all the ages. <br>Do you think this is the best thing to do, if not, implement your idea for filling the null values in a better approach

### I do not think that is the best thing to do, and my idea is to re-calculate the average age in the situation that who has the strong correlation with the `Age`
#### Example:

![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/1age_pclass.png)
#### This is the correlation between age and Pclass, so we can see that the age distribution in the pclass1 and 2 are like the same, but so different with the pclass3. And then  we will consider the Pclass will impact the age prediction for nan<br>
![4](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/2age_sex.png)
#### This is the correlation between age and sex, so we can see that the age distribution in the femal and male are different, also we will consider the Pclass will impact the age prediction for nan <br>
![5](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/4age_embarked.png)
#### This is the correlation between age and Embarked, so we can see that the age distribution in the these three types are different, so we will consider the Pclass will impact the age prediction for nan <br>
![6](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP5/Documentation/Screenshot/3age_fare.png)
#### And This is the correlation between age and Fare, so we can see that the age distribution looks like no obvious change, so we will not consider the Pclass will impact the age prediction for nan
#### Code for Example:
```python
g = sns.FacetGrid(train_df, col='Survived')
g.map(plt.hist, 'Age', bins=20)
plt.show()
g = sns.FacetGrid(train_df, col='Pclass')
g.map(plt.hist, 'Age', bins=20)
plt.show()
g = sns.FacetGrid(train_df, col='Sex')
g.map(plt.hist, 'Age', bins=20)
plt.show()
g = sns.FacetGrid(train_df, col='Embarked')
g.map(plt.hist, 'Age', bins=20)
plt.show()
```

### References
> 1. https://www.analyticsvidhya.com/blog/2015/08/comprehensive-guide-regression/ <br>
> 2. http://scikit-learn.org/stable/modules/clustering.html <br>
> 3. http://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_digits.html <br>
> 4. http://www.kdnuggets.com/2015/11/seven-steps-machine-learning-python.html/2 <br>
> 5. http://beancoder.com/linear-regression-stock-prediction/ <br>

---
## Thank you

`Edited by Hongkun Jin (Max) & Josiah Conely`