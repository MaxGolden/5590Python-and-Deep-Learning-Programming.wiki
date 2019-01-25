# Welcome to Hongkun Jin Wiki <b>ICP1<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: Unknown

---
## Python_Lesson1: Basics of Python

* Code Link: [ICP1_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP1/Source/ICP1.py)

* YouTube Link: None

---

## 1. State differences between Python 2 and Python 3 version

* Since Python 3 is the future, many of today's developers are creating libraries strictly for use with Python 3.  Similarly, many older libraries built for Python 2 are not forwards-compatible.
* In Python 3, text strings are Unicode by default. In Python 2, strings are stored as ASCII by default 
* The print statement has been replaced with a print() function in Python3

## 2. Write a python program for the following:

### 2.1 Take three digits number from the user then reverse it
```
Sample input:
•234
•Sample output:
•432
```
#### Python code
```python
# Question2-1
inpt = input("Please enter your input: ") 
print(inpt[::-1])
```
### 2.2 Take two numbers from user and perform arithmetic operations on them.
#### Python code
```python
# Question2-2 
print('Provide two integer A and B, get sum of them') 
A1 = int(input('enter the first integer: ')) 
B1 = int(input('enter the second integer: '))
 sum1 = A1 + B1 print("The sum of ", A1, "and ", B1, "is", sum1) 
```
## 3. Write a program that accepts a sentence and prints the number of letters, words and digits in Sentence.
```
•Sample input:
•Python CS 5590
•Sample output:
•Letters: 8 words: 3      Digits: 4
```
#### Python Code
```python
# Question3 
user_inpt = input("Please enter your input: ")  

numbers = sum(c.isdigit() for c in user_inpt) 
letters = sum(c.isalpha() for c in user_inpt) 
words = sum(c.isspace() for c in user_inpt) + 1

  print("The number of letters is:", letters) 
print("The number of words is:", words) 
print("The number of digits is:", numbers)
```
## Results of the questions
```
J:\Python3.6.4\python.exe J:/5590Dl/ICP1/part-1/max.py
Please enter your input: 234
432
Provide two integer A and B, get sum of them
enter the first integer: 5
enter the second integer: 10
The sum of  5 and  10 is 15
Please enter your input: Python CS 5590
The number of letters is: 8
The number of words is: 3
The number of digits is: 4

Process finished with exit code 0
```
---
## Thank you

`Edited by Hongkun Jin (Max)`
