# Week 01 - Programming 

This is assignment for week 1, to familiarize you with Github assignments

## Tasks

A) Open the folder `src/` and complete the functions in solution.py file :

1. add two numbers
2. count vowels in a given string
3. compute average of an array of numbers
4. check if a given string is palindrome or not
5. count frequency of words in a given string
6. return the nth Fibonacci number
7. remove duplicates from list, while preserving order
8. count the number of lines in a file
9. parse a csv line into a list without using csv package
10. search for a given element in an unsorted array, from the start
11. compute euclidean distance between two points


B) Testing your code

In the main folder, run unit test using the following command, 
and verify that all the tests pass.

The following command runs all tests in the tests/ folder
```bash 
python -m unittest discover
```

To selectively run each test, for example, run 
```bash 
python -m unittest tests/test_public.py
```

To selective run one class, for example, in 'test_public', run
```bash 
python -m unittest tests.test_public.TestAdd
```

C) Linting

1. Style check your code with flake8 and pylint
```bash 
flake8 src/
```

```bash 
pylint src/
```

2. Update your code style with black, to fix style errors
```bash 
black src/
```
Redo style checks with flake8 and pylint and ensure there are no warnings

D) Submission

After completion of your code, commit it to your repository. Ensure frequent, incremental submissions.
The final submission before deadline will be used for testing.

Do **not** modify test files or any other files, except the ones in src/.

## Dependencies

Install dependencies:

``` bash
pip install -r requirements.txt
```
