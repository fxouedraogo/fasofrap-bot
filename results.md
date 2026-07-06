# FasoFRAP-Bot — Synthetic validation results

T = 4000 decisions, seed = 42. Refutation = AMEND or REJECT.

## Empirical state occupancy (pi0_hat)

| state | baseline | justification gate |
|---|---|---|
| ACCEPT | 0.854 | 0.372 |
| AMEND | 0.128 | 0.595 |
| REJECT | 0.019 | 0.033 |

## Stochastic Refutation Index (baseline)

| subset        |    n |    IRS |     SE |   Wald z |   p-value | significant (5%)   |
|:--------------|-----:|-------:|-------:|---------:|----------:|:-------------------|
| overall       | 4000 | 0.7221 | 0.0055 | 131.6456 |    0.0000 | True               |
| prev = ACCEPT | 3414 | 0.7546 | 0.0054 | 140.6302 |    0.0000 | True               |
| prev = AMEND  |  511 | 0.5434 | 0.0200 |  27.2023 |    0.0000 | True               |
| prev = REJECT |   75 | 0.4625 | 0.0551 |   8.3892 |    0.0000 | True               |

## Stochastic Refutation Index (justification gate)

| subset        |    n |    IRS |     SE |   Wald z |   p-value | significant (5%)   |
|:--------------|-----:|-------:|-------:|---------:|----------:|:-------------------|
| overall       | 4000 | 0.2406 | 0.0075 |  31.9645 |    0.0000 | True               |
| prev = ACCEPT | 1489 | 0.3089 | 0.0128 |  24.0948 |    0.0000 | True               |
| prev = AMEND  | 2378 | 0.2045 | 0.0095 |  21.5822 |    0.0000 | True               |
| prev = REJECT |  133 | 0.1221 | 0.0361 |   3.3809 |    0.0007 | True               |

## Multinomial logit transition estimates (baseline, Wald z-tests)

```
                          MNLogit Regression Results                          
==============================================================================
Dep. Variable:                      y   No. Observations:                 4000
Model:                        MNLogit   Df Residuals:                     3992
Method:                           MLE   Df Model:                            6
Date:                Mon, 06 Jul 2026   Pseudo R-squ.:                  0.1223
Time:                        15:38:14   Log-Likelihood:                -1657.7
converged:                       True   LL-Null:                       -1888.6
Covariance Type:            nonrobust   LLR p-value:                 1.421e-96
===============================================================================
        y=1       coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------
const           0.9420      0.200      4.715      0.000       0.550       1.334
confidence     -4.7037      0.305    -15.411      0.000      -5.302      -4.105
prev_AMEND      1.5166      0.120     12.624      0.000       1.281       1.752
prev_REJECT     1.8320      0.271      6.772      0.000       1.302       2.362
-------------------------------------------------------------------------------
        y=2       coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------
const          -0.4551      0.423     -1.076      0.282      -1.284       0.374
confidence     -5.2557      0.680     -7.732      0.000      -6.588      -3.923
prev_AMEND      0.5151      0.350      1.471      0.141      -0.171       1.201
prev_REJECT     2.2177      0.466      4.762      0.000       1.305       3.130
===============================================================================
```
