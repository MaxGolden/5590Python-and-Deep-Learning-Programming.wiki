# Welcome to Hongkun Jin Wiki <b>ICP2<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## Python_Lesson1: Loops, List, Tuples, Functions in python

* Code Link: [ICP2_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/blob/master/ICP2/Source/)

* YouTube Link: None

---

## 1. Write a program, which finds all the numbers between 100 and 500 such that each digit of the number is odd and then print the numbers.
> For example,111 is the first number between 100 and 500which all the digits are odd.*(you may want to use for loop, and list to program this task)

### Python code

```python
# new empty set for output
output = []
start = 100
while start < 500:
    odd = start
    tot = 0
    while odd > 0:
        dig = odd % 10
        if dig % 2 != 0:
            tot = tot + 1
        odd = odd // 10
    if tot == 3:
        output.append(start)
    start = start + 1
print(output)
```
### Result:
```
/usr/local/bin/python3.6 /Users/hongkunjin/Documents/5590DL/ICP2/Max_ICP2/1_100_500.py
[111, 113, 115, 117, 119, 131, 133, 135, 137, 139, 151, 153, 155, 157, 159, 171, 173, 175, 177, 179, 191, 193, 195, 197, 199, 311, 313, 315, 317, 319, 331, 333, 335, 337, 339, 351, 353, 355, 357, 359, 371, 373, 375, 377, 379, 391, 393, 395, 397, 399]

Process finished with exit code 0

```

## 2. magine that you have a list contains string of: <br /> list=["1", "4", "0", "6", "9"] <br> how can you sort out this list such that the result will be [0,1,4,6,9]

### Python code

```python
A_list = ["1", "4", "0", "6", "9"]

# Int_list = list(map(int, A_list))
Int_list = [int(x) for x in A_list]

Sort_list = sorted(Int_list)

print(A_list)
print(Sort_list)
```
### Result:
```
/usr/local/bin/python3.6 /Users/hongkunjin/Documents/5590DL/ICP2/Max_ICP2/2_list.py
['1', '4', '0', '6', '9']
[0, 1, 4, 6, 9]

Process finished with exit code 0

```

## 3. Write a python program to count number of words and characters in a file for each line and thenprint the output.
> Input:a file includes two line <br> Python Course <br> Deep learning class <br> Output: <br> Python Course --->“word”: 2,“letter”: 12 <br> Deep Learning class --->“word”: 3,“letter”: 17
### Python code

```python
# Read file in python
filename = "input"
in_file = open(filename, 'r')
line = in_file.readline()

# lines in file
# Python readline() yield extra "\n" in between the lines when reading from a text file

while line != "":
    words = line.split()

    num_words = len(words)
    num_letters = len(line) - num_words

    print(line, "\n --->", "word: ", num_words, "letters:", num_letters, "\n")
    line = in_file.readline()
```

### Result

```
/usr/local/bin/python3.6 /Users/hongkunjin/Documents/5590DL/ICP2/Max_ICP2/3_words.py
Python Course
 
 ---> word:  2 letters: 12 

Deep learning class
 
 ---> word:  3 letters: 17 


Process finished with exit code 0

```
---
## Thank you

`Edited by Hongkun Jin (Max)`