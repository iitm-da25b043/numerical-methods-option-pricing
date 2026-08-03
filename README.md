# Week 02 - Equation Solving 

This is assignment for week 2, for solving equations with Python

## Tasks

A) Open the folder `src/` and complete the functions in respective files:

I) Root finding - solution to equations in single variable. 
Implement bisection method and Newton Raphson method in rootfinding.py

II) System of linear equations - solving a system of linear equations
Implement forward elimination with partial pivoting and linalg solver in linear_equations.py

III) Time evolution of single Ordinary Differential Equation
Implement Euler forward time stepping and Scipy IVP solver in ordinary_differential_equations.py

IV) Monte Carlo simulations - experiments to understand the underlying phenomenon
Implement Monte Carlo Simulation in MonteCarloPiEstimator and generate_asset_paths function of monte_carlo.py

Optional : Non graded

V) Partial Differential Equations
Complete the forward difference method and Scipy IVP for options pricing in partial_differential_equations.py

B) Testing your code

In the main folder, run unit test using the following command, 
and verify that all the tests pass.

The following command runs all tests in the tests/ folder
```bash 
python -m unittest discover
```

To selectively run each test, for example, run 
```bash 
python -m unittest tests/test_public_linearequations.py
```

To selective run one class, for example, in 'test_public_linearequations', run
```bash 
python -m unittest tests.test_public_linearequations.TestSimpleLinearEquations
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
