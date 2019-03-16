# Welcome to Hongkun Jin Wiki <b>DL ICP1<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## Python_Lesson7: Python Programming:
Lesson Overview:<br>
In this lesson, we will focus on text processing like unigram, bigram, trigram, tokenization, pos tagging, lemmatization, normalization, entity extraction, language model. Learning these features will help us for more meaningful project as document classification, spelling corrector, document summarization, etc.<br>
In class programming:<br>
In class, we further work on the tokenization, pos-tagging, entity extraction, bigram, and trigram. For all the exercises import the right module from NLTK. You need to go through the slides to find them.<br><br>

* Code Link:  🔗  [ICP7_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP7/Source)

* YouTube Link:  <br><br>

## 1. Extract the following web URL text using BeautifulSoup<br>
> https://en.wikipedia.org/wiki/Google<br>

* Like what we did in the ICP before, I just imported the `BeautifulSoup` package and parser the Wikipedia page.

Code:
```python
def search_spider():
    url = "https://en.wikipedia.org/wiki/Google"
    source_code = urllib.request.urlopen(url)
    soup = BeautifulSoup(source_code, "html.parser")
    body = soup.find('div', {'class': 'mw-parser-output'})
```
The `class - mw-parser-output` is the content of the `google` wikipedia page.<br><br><br>

## 2. Save it in input.txt

* Simple codes to save the content to local as `input.txt`
```python
file = open('input.txt', 'a+', encoding='utf-8')
file.write(str(body.text))
```
And the `imput.txt` is ready for us.<br><br><br>

## 3. Apply the following on the text and show output:
* import `nltk` package and preset
```python
import nltk
sentence = open('input.txt', encoding="utf8").read()
```

### 3.1 Tokenization
Python code:
```python
stokens = nltk.sent_tokenize(sentence)
wtokens = nltk.word_tokenize(sentence)
```
* Print some samles of `stokens` and `wtokens`:
```python
n = 0
for s in stokens:
     n = n + 1
     if n < 4:
         print("+++stoken+++:", s)
n1 = 0
for t in wtokens:
    n1 = n1 + 1
    if n1 < 4:
        print("___wtokens___:", t)
```
* The output:
```
============== Tokenization ==============
+++stoken+++: This article is about the company.
+++stoken+++: For the search engine, see Google Search.
+++stoken+++: For other uses, see Google (disambiguation).
___wtokens___: This
___wtokens___: article
___wtokens___: is
```
This showed three samples.

### 3.2 POS and Lemmatization 
Python Code:
```python
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

n1 = 0
for t in wtokens:
    n1 = n1 + 1
    if n1 < 6:
        print("Lemmatizer:", lemmatizer.lemmatize(t), "With POS=a:", lemmatizer.lemmatize(t, pos="a"))
```
* In here, I used `Lemmatizer` and `pos` for the first 10 words in the sentence. And the outputs:
```
============== POS / Lemmatization ==============
Lemmatizer: This ,    With POS=a: This
Lemmatizer: article ,    With POS=a: article
Lemmatizer: is ,    With POS=a: is
Lemmatizer: about ,    With POS=a: about
Lemmatizer: the ,    With POS=a: the
```
### 3.3 Stemming
Python Code:
```python
from nltk.stem import PorterStemmer
from nltk.stem import LancasterStemmer
from nltk.stem import SnowballStemmer

pStemmer = PorterStemmer()
lStemmer = LancasterStemmer()
sStemmer = SnowballStemmer('english')

n1 = 0
for t in wtokens:
    n1 = n1 + 1
    if n1 < 4:
        print(pStemmer.stem(t), lStemmer.stem(t), sStemmer.stem(t))
```
* The code above just show some examples for using nltk stemmer. And the outputs:
```
============== Stremming ==============
thi thi this
articl artic articl
is is is
```

### 3.4 Trigram
Python Code:
```python
from nltk.util import ngrams
token = nltk.word_tokenize(sentence)

n = 0
for s in stokens:
    n = n + 1
    if n < 2:
        token = nltk.word_tokenize(s)
        bigrams = list(ngrams(token, 2))
        trigrams = list(ngrams(token, 3))
        print("The text:", s, "\nword_tokenize:", token, "\nbigrams:", bigrams, "\ntrigrams", trigrams)
```
* I used the first sentence from the input txt, and got the bigrams and trigrams. The outputs:
```
============== Trigram ==============
The text: This article is about the company. 
word_tokenize: ['This', 'article', 'is', 'about', 'the', 'company', '.'] 
bigrams: [('This', 'article'), ('article', 'is'), ('is', 'about'), ('about', 'the'), ('the', 'company'), ('company', '.')] 
trigrams [('This', 'article', 'is'), ('article', 'is', 'about'), ('is', 'about', 'the'), ('about', 'the', 'company'), ('the', 'company', '.')]
```

### 3.5 Named Entity Recognition
Python Code:
```python
from nltk import word_tokenize, pos_tag, ne_chunk
n = 0
for s in stokens:
    n = n + 1
    if n < 2:
        print(ne_chunk(pos_tag(word_tokenize(s))))
```
* Also used the same first sentence, and output looks like this:
```
============== Named Entity Recognition ==============
(S This/DT article/NN is/VBZ about/IN the/DT company/NN ./.)
```

<br><br>


## 4. Change the classifier in the given code to
* import packages and preset
```python
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn import metrics
from sklearn.naive_bayes import MultinomialNB

twenty_train = fetch_20newsgroups(subset='train', shuffle=True)
tfidf_Vect = TfidfVectorizer()
X_train_tfidf = tfidf_Vect.fit_transform(twenty_train.data)
```

### a. KNeighborsClassifier and see how accuracy changes
Add KNN classifier:
```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=2)
```
Then, train the data and get accuracy:
```python
knn.fit(X_train_tfidf, twenty_train.target)
acc_knn = round(knn.score(X_train_tfidf, twenty_train.target) * 100, 2)
print("KNN accuracy is:", acc_knn / 100)
```
* The output:

![1](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP7/Documentation/a.png)


### b. change the tfidf vectorizer to use bigram and see how the accuracy changes
> TfidfVectorizer(ngram_range=(1,2))

Change the code to:
```python
tfidf_Vect = TfidfVectorizer(ngram_range=(1, 2))
```
And the output is:<br>

![2](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP7/Documentation/b.png)

* Based on the pic, the accuracy is decreased a little bit.

### c. Put argument stop_words='english' and see how accuracy changes
Code change:
```python
tfidf_Vect = TfidfVectorizer(stop_words='english')
```
And the output:<br>
![3](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP7/Documentation/c.png)

* Interestingly, the accuracy of MultinomialNB is increased a little, the accuracy of KNN is decreased though.

<br><br><br>

### References
> 1. https://github.com/wade12/WikiScraper/blob/master/ 
> 2. http://www.w3resource.com/python-exercises/ 
> 3. https://www.learnpython.org/ 

---
## Thank you

`Edited by Hongkun Jin (Max)`