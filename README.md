# Numerical Methods and Option Pricing

Python implementations of common numerical methods, applied to finance problems.

## What's inside

- **Option pricing:** Black-Scholes formula and Monte Carlo simulation for European calls
- **Root finding:** bisection and Newton-Raphson, tested on implied volatility and IRR
- **Linear systems:** Gaussian elimination with partial pivoting
- **ODEs:** Euler's method, compared with SciPy's solver

## Example result

European call with S = K = 100, r = 5%, volatility = 20%, T = 1 year:

| Method | Price |
|---|---|
| Black-Scholes | 10.451 |
| Monte Carlo (100,000 paths, seed 42) | 10.467 |

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover
```

## Credits

Coursework for the DA2401 Machine Learning Lab at IIT Madras. The course provided the starter code, tests and data; I completed the implementations.
