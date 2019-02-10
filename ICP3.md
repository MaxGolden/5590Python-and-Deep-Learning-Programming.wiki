# Welcome to Hongkun Jin Wiki <b>ICP3<b> page

Name: Hongkun Jin / StudentID 16220459 / ClassID: 14

---
## Python_Lesson3: Programming elements:
Object Oriented concepts (classes, constructors, inheritance etc.)

* Code Link:  🔗  [ICP3_Code](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP3/Source)

* YouTube Link: None



## 1. Programming elements: 
Object Oriented concepts (classes, constructors, inheritance etc.)
> a. Create a data member to count the number of Employees <br>

```python
class Employee:
    """
    A class representing employee
    """
    counter = 0
    salary_sum = 0
    def __init__(self, n, f, s, d):
        self.name = n
        self.family = f
        self.salary = s
        self.department = d
        Employee.counter += 1
        Employee.salary_sum = Employee.salary_sum + s
```
#### the `counter` in the code above is to count the number the employees.

> b. Create a constructor to initialize name, family, salary, department <br>
```python
    def __init__(self, n, f, s, d):
        self.name = n
        self.family = f
        self.salary = s
        self.department = d
```
#### I creared the `__init__` to initialize the name, family, salary and department.
> c. Create a function to average salary <br>
```python
    def get_average_salary(self):
        average_salary = self.salary_sum / self.counter
        print("The average salary of employee is ", average_salary)
        return
```
#### I used the `salary_sum` and `counter` to calculate the average salary for all the employees.

> d. Create a Fulltime Employee class and it should inherit the properties of Employee class <br>
```python
class Fulltime(Employee):

    def __init__(self, n, f, s, d):
        Employee.__init__(self, n, f, s, d)
```
#### The subclass `Fulltime` of class `Employee`

> e. Create the instances of Fulltime Employee class and Employee class and call their member functions.
```python
if __name__ == "__main__":
    employee1 = Employee("Jack", "John", 5000, "IT")
    employee2 = Employee("Jason", "JJ", 6000, "IT")
    employee3 = Employee("Max", "Jin", 7600, "IT")
    employee4 = Fulltime("Zel", "Corn", 6700, "IT")
```
#### I created the Fulltime employee zel and employee Jack, Jason and Max as instances.

### And Results:
```
J:\Python3.6.4\python.exe J:/5590Dl/ICP3/Employee_1.py
name :  Jack , family :  John , Salary:  5000 , department:  IT
name :  Jason , family :  JJ , Salary:  6000 , department:  IT
name :  Max , family :  Jin , Salary:  7600 , department:  IT
name :  Zel , family :  Corn , Salary:  6700 , department:  IT
The average salary of employee is  6325.0

Process finished with exit code 0
```

## 2. Web scraping
### Write a simple program that parse a Wiki page mentioned below and follow the instructions:<br> https://en.wikipedia.org/wiki/Deep_learning

> 1. Parse the source code using the Beautiful Soup library and save the parsed code in a variable <br>
```python
    url = "https://en.wikipedia.org/w/index.php?limit="+lim+"&offset=0&search="+sea
    source_code = urllib.request.urlopen(url)
    plain_text = source_code
    soup = BeautifulSoup(plain_text, "html.parser")
    # 2.1 parse source web to a variable
    result_list = soup.find_all('div', {'class': "mw-search-result-heading"})
    print(result_list)
```
#### I used the source code to get the result page by searching `Deep_learning` and the first result in the page is <br> the `https://en.wikipedia.org/wiki/Deep_learning` , and get the one result page and save in a variable, as the code below.
```python
    for div in result_list:
        link = div.find('a')
        href = "https://en.wikipedia.org" + link.get('href')
        if link.get('href').startswith("http"):
            href = link.get('href')
        get_data(href)
        get_data_links(href)
```

> 2. Print out the title of the page <br>
```python
    for div in result_list:
        title_all = div.find('a')
        title = title_all.get('title')
        links = "https://en.wikipedia.org" + title_all.get('href')
        print("titles of the search result page is " + title)
        print("links of the search result page is " + links)
        file_title.write(str(title))
```

#### I print the title of the result page in console and save the tons of links of Deep Learning page in a file

> 3. Find all the links in the page (‘a’ tag) <br>
> 4. Iterate over each tag(above) then return the link using attribute "href" using get
```python
def get_data_links(url):
    source_code = urllib.request.urlopen(url)
    plain_text = source_code
    soup = BeautifulSoup(plain_text, "html.parser")
    # body = soup.find('div', {'class': 'mw-parser-output'})
    # 2.3 the links all in the body
    body = soup.find_all('a')
    for a in body:
        # 2.4 return the link using 'href' using get
        links_all = a.get('href')
        title_page = a.get('title')
        # print(links_all)
        file_link.write(str(links_all))
        file_title.write(str(title_page))
```
#### in the code above, I save all links and titles to files. [Check here for file links](https://github.com/MaxGolden/5590Python-and-Deep-Learning-Programming/tree/master/ICP3/Source/files)

### Result:
```
J:\Python3.6.4\python.exe J:/5590Dl/ICP3/Python_Lesson3/wikiScrap_hongkun.py
type something to search in wiki: Deep_learning
how many results do you want to get?: 1
Creating file Deep_learning
[<div class="mw-search-result-heading"><a data-serp-pos="0" href="/wiki/Deep_learning" title="Deep learning"><span class="searchmatch">Deep</span> <span class="searchmatch">learning</span></a> </div>]
titles of the search result page is Deep learning
links of the search result page is https://en.wikipedia.org/wiki/Deep_learning

Process finished with exit code 0
```
## 3. Numpy
> Using NumPy create random vector of size 15 having only Integers in the range 0-20. <br>
> Write a program to find the most frequent item/value in the vector list.

```python
import numpy as np

x = np.random.random_integers(20, size=(1, 15))
print("Original array:", x)

(values, counts) = np.unique(x, return_counts=True)
ind = np.argmax(counts)
print(values[ind])
```
#### I used the numpy unique and argmax to find most frequent value in the vector list

#### Results
```
J:\Python3.6.4\python.exe J:/5590Dl/ICP3/icp-3.py
Original array: [[13  7 17 13  9 14 13  2 15  7  8 13 11  1 10]]
13

Process finished with exit code 0
```

---
## Thank you

`Edited by Hongkun Jin (Max)`