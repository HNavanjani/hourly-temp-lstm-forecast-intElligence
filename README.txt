=================================================================
LSTM HOURLY TEMPERATURE FORECASTING
hourly-temp-lstm-forecast-intElligence.ipynb
=================================================================

End-to-end LSTM pipeline on hourly climate data covering data
loading, EDA, interactive visualisation, normalisation, sequence
building, model training, evaluation, hyperparameter tuning, and
full-dataset comparison — all with printed numeric outputs at every
stage.

-----------------------------------------------------------------
TABLE OF CONTENTS
-----------------------------------------------------------------

  1.  Project Overview
  2.  Dataset
  3.  Preprocessing & Resampling
  4.  Section 3 — Exploratory Data Analysis
  5.  Section 4 — Interactive Visualisations
  6.  Section 5 — Normalisation
  7.  Section 6 — Sequence Building & Data Split
  8.  Section 7 — Model Architecture
  9.  Section 8 — Training
 10.  Section 9 — Test Set Evaluation
 11.  Section 10 — Final Summary & Conclusions
 12.  Bonus — Hyperparameter Tuning
 13.  Bonus — Full Dataset Comparison
 14.  Limitations & Improvement Recommendations
 15.  Technologies
 16.  How to Run

-----------------------------------------------------------------
1. PROJECT OVERVIEW
-----------------------------------------------------------------

This notebook implements a univariate hourly temperature forecasting
pipeline using a Stacked LSTM neural network. The model learns from
10 historical hours to predict the next hour's temperature. A bonus
section runs an 8-combination hyperparameter grid search and a second
bonus section retrains the best configuration on 8 years of data
(2009-2016) to demonstrate the impact of data volume.

  Sections completed:
  ✓ Section 1  — Library Imports & Dataset Loading
  ✓ Section 2  — Data Cleaning & Preprocessing
  ✓ Section 3  — Exploratory Data Analysis (static plots)
  ✓ Section 4  — Interactive Visualisations (Plotly)
  ✓ Section 5  — Normalisation (MinMaxScaler)
  ✓ Section 6  — Sequence Building & Train/Val/Test Split
  ✓ Section 7  — Model Architecture (Stacked LSTM)
  ✓ Section 8  — Model Training
  ✓ Section 9  — Test Set Evaluation
  ✓ Section 10 — Final Summary & Conclusions
  ✓ Bonus A    — Hyperparameter Tuning (8-combination grid search)
  ✓ Bonus B    — Full Dataset Comparison (2009-2016)

-----------------------------------------------------------------
2. DATASET
-----------------------------------------------------------------

  Source file        : climate_2009.csv
  Raw records        : 10,589
  Columns            : 15 (datetime + 14 meteorological features)
  Recording interval : Every 10 minutes
  Features used      : datetime, T (degC) — temperature only
  Task type          : Univariate time series forecasting

  Full column list:
    Date Time, p (mbar), T (degC), Tpot (K), Tdew (degC), rh (%),
    VPmax (mbar), VPact (mbar), VPdef (mbar), sh (g/kg),
    H2OC (mmol/mol), rho (g/m³), wv (m/s), max. wv (m/s), wd (deg)

  After resampling to hourly:
    Hourly records  : 1,764
    Date range      : 2009-01-01 01:00:00 → 2009-03-15 12:00:00
    Total days      : 73.5 days
    Reduction factor: 10,589 → 1,764 (every 6th record selected)

  Hourly temperature descriptive statistics:
    Count  : 1,764
    Mean   : -0.6572 °C
    Std    :  5.2097 °C
    Min    : -22.76  °C
    Q1     :  -2.85  °C
    Median :  -0.285 °C
    Q3     :   3.01  °C
    Max    :  12.13  °C

-----------------------------------------------------------------
3. PREPROCESSING & RESAMPLING
-----------------------------------------------------------------

  Step 1 : Select datetime and T (degC) columns only
  Step 2 : Convert datetime string to pandas Timestamp
           Format used : %d.%m.%Y %H:%M:%S
  Step 3 : Resample to hourly by selecting every 6th record
           Slice used  : [5::6]  (starts at index 5 = 01:00:00)
  Step 4 : Reset index after resampling

  Resampling logic:
    Original interval : 10 minutes
    Target interval   : 60 minutes
    Method            : Index-based selection (every 6th row)
    Records before    : 10,589
    Records after     : 1,764
    Confirmed via     : printed shape, head, tail, and stats

-----------------------------------------------------------------
4. SECTION 3 — EXPLORATORY DATA ANALYSIS
-----------------------------------------------------------------

Six static matplotlib plots produced, each followed by a printed
numeric summary block.

── Plot 1 — Temperature Distribution ───────────────────────

  Mean          : -0.6572 °C
  Median        : -0.2850 °C
  Std Dev       :  5.2097 °C
  Skewness      : -1.0767  (left-skewed)
  Kurtosis      :  2.0521  (platykurtic)
  IQR range     : -2.85 °C to +3.01 °C
  Lower fence   : -11.64 °C
  Upper fence   : +11.80 °C
  Outlier count :  82 records (4.65%)

── Plot 2 — Time Series ────────────────────────────────────

  Coldest point : -22.76 °C on 2009-01-07
  Warmest point : +12.13 °C on 2009-03-01
  Overall mean  :  -0.6572 °C
  Seasonal trend: Clear warming Jan → Mar

── Plot 3 — Rolling Statistics (7-day window) ──────────────

  Rolling window     : 168 hours (7 days)
  Rolling mean range : -11.4758 °C to +4.9738 °C
  Rolling std range  :   0.7917 °C to +6.3677 °C
  NaN warm-up rows   : 167 (first 167 hours before window fills)

── Plot 4 — Hourly Pattern (Diurnal Cycle) ─────────────────

  Coldest hour (avg) : 06:00 → -2.4611 °C
  Warmest hour (avg) : 15:00 → +2.0895 °C
  Diurnal range      :  4.5505 °C

  All 24 hourly averages:
    00:00 → -1.3058 °C     12:00 → +1.5452 °C
    01:00 → -1.6388 °C     13:00 → +1.8700 °C
    02:00 → -1.8734 °C     14:00 → +1.9862 °C
    03:00 → -2.0366 °C     15:00 → +2.0895 °C
    04:00 → -2.1892 °C     16:00 → +1.9400 °C
    05:00 → -2.3878 °C     17:00 → +1.5600 °C
    06:00 → -2.4611 °C     18:00 → +0.9100 °C
    07:00 → -2.4453 °C     19:00 → +0.2500 °C
    08:00 → -2.3665 °C     20:00 → -0.3600 °C
    09:00 → -1.8497 °C     21:00 → -0.7700 °C
    10:00 → -1.1280 °C     22:00 → -0.9900 °C
    11:00 → +0.4000 °C     23:00 → -1.1400 °C

── Plot 5 — Monthly Statistics ─────────────────────────────

  Month      Mean        Min        Max       Std
  January  -3.6088 °C  -22.76 °C  +6.68 °C  5.5712 °C
  February +0.1728 °C  -11.12 °C  +8.96 °C  3.4130 °C
  March    +4.0286 °C   -2.38 °C +12.13 °C  2.6282 °C

── Plot 6 — Outlier Detection ──────────────────────────────

  Q1             : -2.85  °C
  Q3             : +3.01  °C
  IQR            :  5.86  °C
  Lower fence    : -11.64 °C
  Upper fence    : +11.80 °C
  Outlier count  :  82 records
  Outlier %      :  4.65%
  Concentration  : Jan 5-11 cold snap (values down to -22.76 °C)

-----------------------------------------------------------------
5. SECTION 4 — INTERACTIVE VISUALISATIONS
-----------------------------------------------------------------

Six Plotly-based interactive charts replicate the Section 3 static
plots exactly with added hover tooltips, zoom, and pan capability.
Numeric summaries are printed and confirmed to match static outputs.

  Interactive Plot 1 — Distribution  : Skewness -1.0767, Mean -0.6572 °C
  Interactive Plot 2 — Time Series   : Coldest -22.76 °C, Warmest +12.13 °C
  Interactive Plot 3 — Rolling Stats : Mean -11.4758 to +4.9738 °C
  Interactive Plot 4 — Hourly Pattern: Coldest 06:00, Warmest 15:00
  Interactive Plot 5 — Monthly Stats : Jan -3.61, Feb +0.17, Mar +4.03 °C
  Interactive Plot 6 — Outliers      : 82 records (4.65%), hover shows datetime

  Note: Helper columns (hour, month, day) are removed at section end
  to keep the dataframe clean for downstream steps.

-----------------------------------------------------------------
6. SECTION 5 — NORMALISATION
-----------------------------------------------------------------

  Method : MinMaxScaler (sklearn.preprocessing)

  Critical design decision: Scaler is fitted ONLY on the training
  portion (first 1,400 records) to prevent data leakage. It is then
  applied to the full dataset for transformation.

  Before normalisation:
    Min  : -22.76  °C
    Max  : +12.13  °C
    Mean :  -0.6572 °C
    Std  :   5.2097 °C

  Scaler parameters (fitted on training data only):
    Data min seen during fit : -22.76 °C
    Data max seen during fit :  +8.96 °C
    Scale factor             :  0.031526 per °C

  After normalisation (full dataset):
    Min  : 0.000000
    Max  : 1.099937
    Mean : 0.696811
    Std  : 0.164240

  Values outside [0, 1] : 20 records
  Cause: Test/val period contains temperatures above the training
  maximum of +8.96 °C. The dataset's true max (+12.13 °C) is never
  seen during scaler fitting. These 20 out-of-range values are a
  key source of difficulty during test evaluation.

-----------------------------------------------------------------
7. SECTION 6 — SEQUENCE BUILDING & DATA SPLIT
-----------------------------------------------------------------

  Function : Sequential_Input_LSTM(df, input_sequence)
  Logic    : Sliding window — each row of X holds n_input historical
             scaled values; corresponding y is the next value.

  Parameters:
    n_input (lookback) : 10 hours
    Total sequences    : 1,754  (1,764 − 10 warm-up steps)
    Input shape (LSTM) : (samples, 10 timesteps, 1 feature)

  First sequence example:
    X[0] : [0.4637, 0.4376, 0.4398, 0.4322, 0.4139,
             0.4127, 0.4284, 0.4622, 0.4760, 0.4956]
    y[0] : 0.4839

  Train / Validation / Test split:
    Split       Index Range     Sequences   Days
    Train       0    – 1399     1,400       58.33
    Validation  1400 – 1599       200        8.33
    Test        1600 – 1753       154        6.42
    Total                       1,754       73.08

  Scaled statistics per split:
    Split       Scaled Min   Scaled Max   Scaled Mean
    Train       0.0000       1.0000       0.6610
    Validation  0.6425       1.0999       0.8382
    Test        0.7059       1.0441       0.8551

  Test period covers 2009-03-09 to 2009-03-15 — the warmest
  segment of the dataset, warmer than the entire training set.

-----------------------------------------------------------------
8. SECTION 7 — MODEL ARCHITECTURE
-----------------------------------------------------------------

  Model type : Stacked (Deep) LSTM → Dense regression head

  Layer                  Output Shape          Param #
  ----------------------------------------------------------
  lstm   (LSTM)          (None, 10, 100)        40,800
  lstm_1 (LSTM)          (None, 10, 100)        80,400
  lstm_2 (LSTM)          (None, 50)             30,200
  dense  (Dense / ReLU)  (None, 8)                 408
  dense_1(Dense / Linear)(None, 1)                   9
  ----------------------------------------------------------
  Total params           :  151,817  (593.04 KB)
  Trainable params       :  151,817
  Non-trainable params   :        0

  Hyperparameters:
    LSTM Layer 1     : 100 units, return_sequences=True
    LSTM Layer 2     : 100 units, return_sequences=True
    LSTM Layer 3     :  50 units, return_sequences=False (bottleneck)
    Dense Layer 1    :   8 units, ReLU activation
    Dense Layer 2    :   1 unit,  linear activation (output)
    Optimizer        : Adam (learning rate = 0.0001)
    Loss function    : Mean Squared Error (MSE)
    Metric           : Root Mean Squared Error (RMSE)
    EarlyStopping    : patience=2, monitor=val_loss,
                       restore_best_weights=True
    Max epochs       : 50
    Batch size       : 32 (Keras default)

-----------------------------------------------------------------
9. SECTION 8 — TRAINING
-----------------------------------------------------------------

  Max epochs configured : 50
  Epochs actually run   :  4  (EarlyStopping triggered at epoch 4)
  Best epoch            :  2  (lowest val_loss recorded)
  Total training time   : 16.83 seconds

  Full epoch-by-epoch log:
    Epoch   Train Loss   Train RMSE   Val Loss    Val RMSE
    1       0.356420     0.597009     0.322072    0.567514
    2       0.056114     0.236884     0.009213    0.095983  ← best
    3       0.009192     0.095873     0.009446    0.097189
    4       0.008940     0.094551     0.009850    0.099248

  Training summary:
    Train loss reduction (epoch 1→4) : 0.347480  (-97.5%)
    Val loss reduction   (epoch 1→4) : 0.312222  (-96.9%)
    Final overfitting gap (val-train) : 0.000910
    Overfitting status               : Healthy — model generalising well

  Note: EarlyStopping fires at epoch 4 because val_loss increased
  for 2 consecutive epochs after the best at epoch 2. Weights are
  automatically restored to epoch 2 values.

-----------------------------------------------------------------
10. SECTION 9 — TEST SET EVALUATION
-----------------------------------------------------------------

  Test window    : 2009-03-09 03:00:00 → 2009-03-15 12:00:00
  Test sequences : 154

  Scaled domain metrics:
    Test MSE  (loss) : 0.008153
    Test RMSE        : 0.090297

  Real °C metrics (after inverse transform):
    MAE  (Mean Absolute Error)          : 2.0174 °C
    MSE  (Mean Squared Error)           : 8.2037 °C²
    RMSE (Root Mean Squared Error)      : 2.8642 °C
    MAPE (Mean Abs Percentage Error)    : 181.9775 %
    R²   (Coefficient of Determination) : -0.3191

  Prediction vs actual ranges:
    Metric     Predicted     Actual
    Min        0.3064 °C    -0.37  °C
    Max        7.4906 °C    10.36  °C

  Error statistics:
    Mean error (bias)  : +1.0131 °C  (systematic overestimation)
    Std of errors      :  2.6878 °C
    Max overestimate   : +9.5694 °C  at 2009-03-14 13:00
    Max underestimate  : -4.7913 °C  at 2009-03-14 02:00

  Scatter plot analysis (Predicted vs Actual):
    Points within ±0.5 °C (on y=x) :  38  (24.7%)
    Points overestimated (above y=x):  62  (40.3%)
    Points underestimated (below y=x): 92  (59.7%)

  First 10 test predictions:
    Datetime             Actual (°C)   Predicted (°C)   Error (°C)
    2009-03-09 03:00       3.32          4.021           -0.701
    2009-03-09 04:00       2.76          3.926           -1.166
    2009-03-09 05:00       2.17          3.834           -1.664
    2009-03-09 06:00       2.16          3.679           -1.519
    2009-03-09 07:00       1.85          3.457           -1.607
    2009-03-09 08:00       2.30          3.229           -0.929
    2009-03-09 09:00       3.55          2.973           +0.577
    2009-03-09 10:00       4.10          2.713           +1.387
    2009-03-09 11:00       4.94          2.521           +2.419
    2009-03-09 12:00       4.35          2.269           +2.081

  Last 10 test predictions:
    Datetime             Actual (°C)   Predicted (°C)   Error (°C)
    2009-03-15 03:00       6.70          6.352           +0.348
    2009-03-15 04:00       6.13          6.036           +0.094
    2009-03-15 05:00       5.75          5.735           +0.015
    2009-03-15 06:00       5.86          5.516           +0.344
    2009-03-15 07:00       5.45          5.435           +0.015
    2009-03-15 08:00       5.78          5.346           +0.434
    2009-03-15 09:00       6.13          5.274           +0.856
    2009-03-15 10:00       5.26          5.185           +0.075
    2009-03-15 11:00       5.87          5.089           +0.781
    2009-03-15 12:00       6.19          4.867           +1.323

-----------------------------------------------------------------
11. SECTION 10 — FINAL SUMMARY & CONCLUSIONS
-----------------------------------------------------------------

Why scaled metrics look good but real °C metrics are poor:

  The scaled RMSE of 0.090 appears healthy, but the real °C RMSE
  of 2.86 °C and R² of -0.3191 reveal that the model performs
  worse than simply predicting the test-set mean. The root cause is
  distribution shift: the model was trained on cold winter data
  (Jan-Feb, mean approx -1.76 °C) but tested on the warmest week
  of March (mean approx +5.4 °C). Additionally, 20 test records
  exceed the scaler's fitted maximum of +8.96 °C, mapping above
  1.0 in scaled space and outside the model's learned range.

  Strengths:
    - Very fast convergence: 97.5% loss reduction in 4 epochs
    - Healthy train/val gap (0.000910) — no overfitting detected
    - Reasonable accuracy in final test days (Mar 13-15)

  Weaknesses:
    - Negative R² (-0.3191) — worse than a mean baseline
    - MAPE of 181.98% — unsuitable for practical forecasting
    - Systematic positive bias of +1.01 °C
    - Prediction range compressed: 0.31–7.49 °C vs 0.37–10.36 °C actual

-----------------------------------------------------------------
12. BONUS — HYPERPARAMETER TUNING
-----------------------------------------------------------------

  Grid search over 8 configurations to find an improved model.

  Search grid:
    LSTM units    : [64, 128]
    Learning rates: [0.001, 0.0001]
    n_input values: [10, 24]
    Total combinations: 8

  Full results table:
    #   Units   LR       n_inp  Epochs  Val MSE   RMSE(°C)  MAE(°C)   R²       Time(s)
    1    64    0.001      10     16     0.003117   1.5964    1.2488    0.5902    45.49
    2    64    0.001      24      7     0.008328   2.8524    2.1628   -0.2291    41.61
    3    64    0.0001     10      7     0.009460   3.0055    2.2006   -0.4524    29.65
    4    64    0.0001     24      5     0.007853   2.7634    2.0918   -0.1535    35.48
    5   128    0.001      10     23     0.000582   0.7834    0.6031    0.9013    77.59
    6*  128    0.001      24     22     0.000495   0.7521    0.5722    0.9146   127.72
    7   128    0.0001     10      7     0.008765   2.7574    1.9675   -0.2226    33.71
    8   128    0.0001     24      6     0.008741   2.8530    2.1344   -0.2296    44.30
    * Best configuration

  Best configuration (combo #6):
    LSTM units     : 128
    Learning rate  : 0.001
    n_input        : 24 hours
    Epochs trained : 22
    Val MSE        : 0.000495
    Test RMSE      : 0.7521 °C
    Test MAE       : 0.5722 °C
    Test R²        : 0.9146

  Baseline vs best tuned comparison:
    Metric              Baseline (model1)   Best Tuned (combo 6)
    LSTM units          100 / 100 / 50      128 / 128 / 64
    Learning rate       0.0001              0.001
    n_input             10                  24
    Epochs trained       4                  22
    Val MSE             0.009213            0.000495
    Test RMSE (°C)      2.8642              0.7521
    Test MAE  (°C)      2.0174              0.5722
    Test R²            -0.3191              0.9146
    RMSE improvement    —                  -73.74%

  Key insight: Learning rate 0.001 with 128 units is the decisive
  factor. The larger learning rate enables meaningful weight updates
  within a small dataset. A 24-hour lookback captures one full
  diurnal cycle, providing richer temporal context.

-----------------------------------------------------------------
13. BONUS — FULL DATASET COMPARISON
-----------------------------------------------------------------

  The best tuned configuration was retrained on climate_2009_2016.csv
  covering 8 full years to demonstrate the impact of data volume.

  Dataset comparison:
    Metric               Small dataset       Full dataset
    Source file          climate_2009.csv    climate_2009_2016.csv
    Raw records          10,589              420,551
    Hourly records        1,764               70,091
    Days covered             73.5              2,920.46
    Temp mean (°C)           -0.6572               9.4505
    Temp std  (°C)            5.2097               8.4234
    Temp min  (°C)          -22.76               -22.76
    Temp max  (°C)           12.13                37.28
    Training sequences    1,400               56,072
    Data multiplier       1×                  40.1×

  Three-way performance comparison:
    Model                   Test RMSE (°C)   Test R²   vs Baseline
    Baseline (model1)           2.8642        -0.3191   —
    Tuned (small dataset)       0.7521         0.9146   -73.74%
    Best (full dataset)         0.7378         0.9911   -74.24%

  The full dataset model achieves R² of 0.9911, confirming that the
  core bottleneck in the baseline was insufficient training data
  covering only a single cold-season quarter.

-----------------------------------------------------------------
14. LIMITATIONS & IMPROVEMENT RECOMMENDATIONS
-----------------------------------------------------------------

  Limitations documented in the notebook:

    [1] Small dataset
        Only 73.5 days of data — insufficient for seasonal patterns

    [2] Few training epochs
        Only 4 epochs trained — more data enables stable convergence

    [3] MinMaxScaler sensitivity
        20 test records exceed scaler range — RobustScaler handles
        outliers better and reduces extrapolation risk

    [4] Univariate model
        Only temperature used — pressure, humidity, and wind speed
        could significantly improve prediction accuracy

    [5] Short lookback (n=10)
        10-hour window is shorter than one full diurnal cycle —
        extending to 24 or 48 hours captures day/night patterns

    [6] Diurnal amplitude compression
        Model compresses prediction range vs actual — attention
        mechanisms or deeper architectures may help

    [7] Systematic bias of +1.01 °C
        Post-hoc bias correction could reduce mean error to near zero

    [8] Negative R² on baseline
        Model underperforms mean baseline — more data and tuning
        are essential before any production use

  Recommended next steps (from notebook):
    - Use full 2009-2016 dataset
    - Tune hyperparameters (LR, units, n_input)
    - Switch to RobustScaler
    - Add multivariate features (pressure, humidity, wind)
    - Extend n_input to 24 or 48 hours

-----------------------------------------------------------------
15. TECHNOLOGIES
-----------------------------------------------------------------

  Core libraries:
    pandas            — data loading, resampling, datetime handling
    numpy             — numerical operations, sequence building
    matplotlib        — static EDA plots (Sections 3, 8, 9)
    seaborn           — statistical visualisations
    plotly            — interactive charts (Section 4)
      (graph_objects + express + make_subplots)
    scikit-learn      — MinMaxScaler, train/test split
    tensorflow.keras  — LSTM model, training, evaluation
      (Sequential, InputLayer, LSTM, Dense,
       EarlyStopping, Adam, MSE, RMSE)
    time              — training duration measurement
    itertools         — hyperparameter grid combination generation
    warnings          — FutureWarning suppression

  Runtime environment:
    Windows (Anaconda), TensorFlow with TF1 compatibility layer
    (deprecation warnings from keras/backend.py and tf_utils.py)

=================================================================
END OF README
=================================================================