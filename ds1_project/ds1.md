```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
```


```python
import pandas as pd

data = pd.read_csv('sales_data_sample.csv', encoding='latin1')
print(data.head())

```

       ORDERNUMBER  QUANTITYORDERED  PRICEEACH  ORDERLINENUMBER    SALES  \
    0        10107               30      95.70                2  2871.00   
    1        10121               34      81.35                5  2765.90   
    2        10134               41      94.74                2  3884.34   
    3        10145               45      83.26                6  3746.70   
    4        10159               49     100.00               14  5205.27   
    
             ORDERDATE   STATUS  QTR_ID  MONTH_ID  YEAR_ID  ...  \
    0   2/24/2003 0:00  Shipped       1         2     2003  ...   
    1    5/7/2003 0:00  Shipped       2         5     2003  ...   
    2    7/1/2003 0:00  Shipped       3         7     2003  ...   
    3   8/25/2003 0:00  Shipped       3         8     2003  ...   
    4  10/10/2003 0:00  Shipped       4        10     2003  ...   
    
                        ADDRESSLINE1  ADDRESSLINE2           CITY STATE  \
    0        897 Long Airport Avenue           NaN            NYC    NY   
    1             59 rue de l'Abbaye           NaN          Reims   NaN   
    2  27 rue du Colonel Pierre Avia           NaN          Paris   NaN   
    3             78934 Hillside Dr.           NaN       Pasadena    CA   
    4                7734 Strong St.           NaN  San Francisco    CA   
    
      POSTALCODE COUNTRY TERRITORY CONTACTLASTNAME CONTACTFIRSTNAME DEALSIZE  
    0      10022     USA       NaN              Yu             Kwai    Small  
    1      51100  France      EMEA         Henriot             Paul    Small  
    2      75508  France      EMEA        Da Cunha           Daniel   Medium  
    3      90003     USA       NaN           Young            Julie   Medium  
    4        NaN     USA       NaN           Brown            Julie   Medium  
    
    [5 rows x 25 columns]
    


```python
import pandas as pd

data = pd.read_csv('sales_data_sample.csv', encoding='latin1')

print(data.head())

```

       ORDERNUMBER  QUANTITYORDERED  PRICEEACH  ORDERLINENUMBER    SALES  \
    0        10107               30      95.70                2  2871.00   
    1        10121               34      81.35                5  2765.90   
    2        10134               41      94.74                2  3884.34   
    3        10145               45      83.26                6  3746.70   
    4        10159               49     100.00               14  5205.27   
    
             ORDERDATE   STATUS  QTR_ID  MONTH_ID  YEAR_ID  ...  \
    0   2/24/2003 0:00  Shipped       1         2     2003  ...   
    1    5/7/2003 0:00  Shipped       2         5     2003  ...   
    2    7/1/2003 0:00  Shipped       3         7     2003  ...   
    3   8/25/2003 0:00  Shipped       3         8     2003  ...   
    4  10/10/2003 0:00  Shipped       4        10     2003  ...   
    
                        ADDRESSLINE1  ADDRESSLINE2           CITY STATE  \
    0        897 Long Airport Avenue           NaN            NYC    NY   
    1             59 rue de l'Abbaye           NaN          Reims   NaN   
    2  27 rue du Colonel Pierre Avia           NaN          Paris   NaN   
    3             78934 Hillside Dr.           NaN       Pasadena    CA   
    4                7734 Strong St.           NaN  San Francisco    CA   
    
      POSTALCODE COUNTRY TERRITORY CONTACTLASTNAME CONTACTFIRSTNAME DEALSIZE  
    0      10022     USA       NaN              Yu             Kwai    Small  
    1      51100  France      EMEA         Henriot             Paul    Small  
    2      75508  France      EMEA        Da Cunha           Daniel   Medium  
    3      90003     USA       NaN           Young            Julie   Medium  
    4        NaN     USA       NaN           Brown            Julie   Medium  
    
    [5 rows x 25 columns]
    


```python
# Check for nulls
print(data.isnull().sum())

# Optionally drop or fill nulls
data = data.dropna()
# or fill missing values:
# data = data.fillna(0)

```

    ORDERNUMBER            0
    QUANTITYORDERED        0
    PRICEEACH              0
    ORDERLINENUMBER        0
    SALES                  0
    ORDERDATE              0
    STATUS                 0
    QTR_ID                 0
    MONTH_ID               0
    YEAR_ID                0
    PRODUCTLINE            0
    MSRP                   0
    PRODUCTCODE            0
    CUSTOMERNAME           0
    PHONE                  0
    ADDRESSLINE1           0
    ADDRESSLINE2        2521
    CITY                   0
    STATE               1486
    POSTALCODE            76
    COUNTRY                0
    TERRITORY           1074
    CONTACTLASTNAME        0
    CONTACTFIRSTNAME       0
    DEALSIZE               0
    dtype: int64
    


```python
# Check for nulls
print(data.isnull().sum())

# Optionally drop or fill nulls
data = data.dropna()
# or fill missing values:
# data = data.fillna(0)

```

    ORDERNUMBER         0
    QUANTITYORDERED     0
    PRICEEACH           0
    ORDERLINENUMBER     0
    SALES               0
    ORDERDATE           0
    STATUS              0
    QTR_ID              0
    MONTH_ID            0
    YEAR_ID             0
    PRODUCTLINE         0
    MSRP                0
    PRODUCTCODE         0
    CUSTOMERNAME        0
    PHONE               0
    ADDRESSLINE1        0
    ADDRESSLINE2        0
    CITY                0
    STATE               0
    POSTALCODE          0
    COUNTRY             0
    TERRITORY           0
    CONTACTLASTNAME     0
    CONTACTFIRSTNAME    0
    DEALSIZE            0
    dtype: int64
    


```python
# Convert ORDERDATE to datetime
data['ORDERDATE'] = pd.to_datetime(data['ORDERDATE'])

# Create numeric features like day, month, year
data['day'] = data['ORDERDATE'].dt.day
data['month'] = data['ORDERDATE'].dt.month
data['year'] = data['ORDERDATE'].dt.year

```


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

```


```python
# Read CSV (fix encoding for Kaggle file)
data = pd.read_csv('sales_data_sample.csv', encoding='latin1')

# Check first few rows
print(data.head())

```

       ORDERNUMBER  QUANTITYORDERED  PRICEEACH  ORDERLINENUMBER    SALES  \
    0        10107               30      95.70                2  2871.00   
    1        10121               34      81.35                5  2765.90   
    2        10134               41      94.74                2  3884.34   
    3        10145               45      83.26                6  3746.70   
    4        10159               49     100.00               14  5205.27   
    
             ORDERDATE   STATUS  QTR_ID  MONTH_ID  YEAR_ID  ...  \
    0   2/24/2003 0:00  Shipped       1         2     2003  ...   
    1    5/7/2003 0:00  Shipped       2         5     2003  ...   
    2    7/1/2003 0:00  Shipped       3         7     2003  ...   
    3   8/25/2003 0:00  Shipped       3         8     2003  ...   
    4  10/10/2003 0:00  Shipped       4        10     2003  ...   
    
                        ADDRESSLINE1  ADDRESSLINE2           CITY STATE  \
    0        897 Long Airport Avenue           NaN            NYC    NY   
    1             59 rue de l'Abbaye           NaN          Reims   NaN   
    2  27 rue du Colonel Pierre Avia           NaN          Paris   NaN   
    3             78934 Hillside Dr.           NaN       Pasadena    CA   
    4                7734 Strong St.           NaN  San Francisco    CA   
    
      POSTALCODE COUNTRY TERRITORY CONTACTLASTNAME CONTACTFIRSTNAME DEALSIZE  
    0      10022     USA       NaN              Yu             Kwai    Small  
    1      51100  France      EMEA         Henriot             Paul    Small  
    2      75508  France      EMEA        Da Cunha           Daniel   Medium  
    3      90003     USA       NaN           Young            Julie   Medium  
    4        NaN     USA       NaN           Brown            Julie   Medium  
    
    [5 rows x 25 columns]
    


```python
print(data.isnull().sum())

# Optionally drop rows with missing values:
data = data.dropna()

# OR fill missing values:
# data = data.fillna(0)

```

    ORDERNUMBER            0
    QUANTITYORDERED        0
    PRICEEACH              0
    ORDERLINENUMBER        0
    SALES                  0
    ORDERDATE              0
    STATUS                 0
    QTR_ID                 0
    MONTH_ID               0
    YEAR_ID                0
    PRODUCTLINE            0
    MSRP                   0
    PRODUCTCODE            0
    CUSTOMERNAME           0
    PHONE                  0
    ADDRESSLINE1           0
    ADDRESSLINE2        2521
    CITY                   0
    STATE               1486
    POSTALCODE            76
    COUNTRY                0
    TERRITORY           1074
    CONTACTLASTNAME        0
    CONTACTFIRSTNAME       0
    DEALSIZE               0
    dtype: int64
    


```python
data['ORDERDATE'] = pd.to_datetime(data['ORDERDATE'])

```


```python
data['day'] = data['ORDERDATE'].dt.day
data['month'] = data['ORDERDATE'].dt.month
data['year'] = data['ORDERDATE'].dt.year

```


```python
data = pd.get_dummies(data, columns=['PRODUCTLINE'], drop_first=True)

```


```python
X = data.drop(['ORDERNUMBER', 'ORDERDATE', 'STATUS', 'SALES'], axis=1)
y = data['SALES']

```


```python
print(X.head())

```

        QUANTITYORDERED  PRICEEACH  ORDERLINENUMBER  QTR_ID  MONTH_ID  YEAR_ID  \
    10               37     100.00                1       1         2     2004   
    21               20      72.55               13       4        12     2004   
    40               21     100.00                9       3         7     2004   
    47               30     100.00                1       4        11     2004   
    51               24     100.00                4       1         3     2005   
    
        MSRP PRODUCTCODE                CUSTOMERNAME            PHONE  ...  \
    10    95    S10_1678  Australian Collectors, Co.     03 9520 4555  ...   
    21    95    S10_1678   Souveniers And Things Co.  +61 2 9495 8555  ...   
    40   214    S10_1949   Souveniers And Things Co.  +61 2 9495 8555  ...   
    47   214    S10_1949  Australian Collectors, Co.     03 9520 4555  ...   
    51   214    S10_1949     Anna's Decorations, Ltd     02 9936 8555  ...   
    
       CONTACTFIRSTNAME DEALSIZE day month  year PRODUCTLINE_Motorcycles  \
    10            Peter   Medium  20     2  2004                    True   
    21           Adrian    Small  17    12  2004                    True   
    40           Adrian   Medium  19     7  2004                   False   
    47            Peter   Medium  29    11  2004                   False   
    51             Anna    Small   9     3  2005                   False   
    
       PRODUCTLINE_Planes PRODUCTLINE_Ships PRODUCTLINE_Trucks and Buses  \
    10              False             False                        False   
    21              False             False                        False   
    40              False             False                        False   
    47              False             False                        False   
    51              False             False                        False   
    
       PRODUCTLINE_Vintage Cars  
    10                    False  
    21                    False  
    40                    False  
    47                    False  
    51                    False  
    
    [5 rows x 28 columns]
    


```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

```


```python
model = LinearRegression()
model.fit(X_train, y_train)

```


    ---------------------------------------------------------------------------

    ValueError                                Traceback (most recent call last)

    Cell In[21], line 2
          1 model = LinearRegression()
    ----> 2 model.fit(X_train, y_train)
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\sklearn\base.py:1473, in _fit_context.<locals>.decorator.<locals>.wrapper(estimator, *args, **kwargs)
       1466     estimator._validate_params()
       1468 with config_context(
       1469     skip_parameter_validation=(
       1470         prefer_skip_nested_validation or global_skip_validation
       1471     )
       1472 ):
    -> 1473     return fit_method(estimator, *args, **kwargs)
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\sklearn\linear_model\_base.py:609, in LinearRegression.fit(self, X, y, sample_weight)
        605 n_jobs_ = self.n_jobs
        607 accept_sparse = False if self.positive else ["csr", "csc", "coo"]
    --> 609 X, y = self._validate_data(
        610     X,
        611     y,
        612     accept_sparse=accept_sparse,
        613     y_numeric=True,
        614     multi_output=True,
        615     force_writeable=True,
        616 )
        618 has_sw = sample_weight is not None
        619 if has_sw:
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\sklearn\base.py:650, in BaseEstimator._validate_data(self, X, y, reset, validate_separately, cast_to_ndarray, **check_params)
        648         y = check_array(y, input_name="y", **check_y_params)
        649     else:
    --> 650         X, y = check_X_y(X, y, **check_params)
        651     out = X, y
        653 if not no_val_X and check_params.get("ensure_2d", True):
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\sklearn\utils\validation.py:1301, in check_X_y(X, y, accept_sparse, accept_large_sparse, dtype, order, copy, force_writeable, force_all_finite, ensure_2d, allow_nd, multi_output, ensure_min_samples, ensure_min_features, y_numeric, estimator)
       1296         estimator_name = _check_estimator_name(estimator)
       1297     raise ValueError(
       1298         f"{estimator_name} requires y to be passed, but the target y is None"
       1299     )
    -> 1301 X = check_array(
       1302     X,
       1303     accept_sparse=accept_sparse,
       1304     accept_large_sparse=accept_large_sparse,
       1305     dtype=dtype,
       1306     order=order,
       1307     copy=copy,
       1308     force_writeable=force_writeable,
       1309     force_all_finite=force_all_finite,
       1310     ensure_2d=ensure_2d,
       1311     allow_nd=allow_nd,
       1312     ensure_min_samples=ensure_min_samples,
       1313     ensure_min_features=ensure_min_features,
       1314     estimator=estimator,
       1315     input_name="X",
       1316 )
       1318 y = _check_y(y, multi_output=multi_output, y_numeric=y_numeric, estimator=estimator)
       1320 check_consistent_length(X, y)
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\sklearn\utils\validation.py:929, in check_array(array, accept_sparse, accept_large_sparse, dtype, order, copy, force_writeable, force_all_finite, ensure_2d, allow_nd, ensure_min_samples, ensure_min_features, estimator, input_name)
        924 if pandas_requires_conversion:
        925     # pandas dataframe requires conversion earlier to handle extension dtypes with
        926     # nans
        927     # Use the original dtype for conversion if dtype is None
        928     new_dtype = dtype_orig if dtype is None else dtype
    --> 929     array = array.astype(new_dtype)
        930     # Since we converted here, we do not need to convert again later
        931     dtype = None
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\generic.py:6643, in NDFrame.astype(self, dtype, copy, errors)
       6637     results = [
       6638         ser.astype(dtype, copy=copy, errors=errors) for _, ser in self.items()
       6639     ]
       6641 else:
       6642     # else, only a single dtype is given
    -> 6643     new_data = self._mgr.astype(dtype=dtype, copy=copy, errors=errors)
       6644     res = self._constructor_from_mgr(new_data, axes=new_data.axes)
       6645     return res.__finalize__(self, method="astype")
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\internals\managers.py:430, in BaseBlockManager.astype(self, dtype, copy, errors)
        427 elif using_copy_on_write():
        428     copy = False
    --> 430 return self.apply(
        431     "astype",
        432     dtype=dtype,
        433     copy=copy,
        434     errors=errors,
        435     using_cow=using_copy_on_write(),
        436 )
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\internals\managers.py:363, in BaseBlockManager.apply(self, f, align_keys, **kwargs)
        361         applied = b.apply(f, **kwargs)
        362     else:
    --> 363         applied = getattr(b, f)(**kwargs)
        364     result_blocks = extend_blocks(applied, result_blocks)
        366 out = type(self).from_blocks(result_blocks, self.axes)
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\internals\blocks.py:758, in Block.astype(self, dtype, copy, errors, using_cow, squeeze)
        755         raise ValueError("Can not squeeze with more than one column.")
        756     values = values[0, :]  # type: ignore[call-overload]
    --> 758 new_values = astype_array_safe(values, dtype, copy=copy, errors=errors)
        760 new_values = maybe_coerce_values(new_values)
        762 refs = None
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\dtypes\astype.py:237, in astype_array_safe(values, dtype, copy, errors)
        234     dtype = dtype.numpy_dtype
        236 try:
    --> 237     new_values = astype_array(values, dtype, copy=copy)
        238 except (ValueError, TypeError):
        239     # e.g. _astype_nansafe can fail on object-dtype of strings
        240     #  trying to convert to float
        241     if errors == "ignore":
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\dtypes\astype.py:182, in astype_array(values, dtype, copy)
        179     values = values.astype(dtype, copy=copy)
        181 else:
    --> 182     values = _astype_nansafe(values, dtype, copy=copy)
        184 # in pandas we don't store numpy str dtypes, so convert to object
        185 if isinstance(dtype, np.dtype) and issubclass(values.dtype.type, str):
    

    File ~\AppData\Local\Programs\Python\Python312\Lib\site-packages\pandas\core\dtypes\astype.py:133, in _astype_nansafe(arr, dtype, copy, skipna)
        129     raise ValueError(msg)
        131 if copy or arr.dtype == object or dtype == object:
        132     # Explicit copy, or required since NumPy can't view from / to object.
    --> 133     return arr.astype(dtype, copy=True)
        135 return arr.astype(dtype, copy=copy)
    

    ValueError: could not convert string to float: 'S700_2047'



```python
print(X.dtypes)

```

    QUANTITYORDERED                   int64
    PRICEEACH                       float64
    ORDERLINENUMBER                   int64
    QTR_ID                            int64
    MONTH_ID                          int64
    YEAR_ID                           int64
    MSRP                              int64
    PRODUCTCODE                      object
    CUSTOMERNAME                     object
    PHONE                            object
    ADDRESSLINE1                     object
    ADDRESSLINE2                     object
    CITY                             object
    STATE                            object
    POSTALCODE                       object
    COUNTRY                          object
    TERRITORY                        object
    CONTACTLASTNAME                  object
    CONTACTFIRSTNAME                 object
    DEALSIZE                         object
    day                               int32
    month                             int32
    year                              int32
    PRODUCTLINE_Motorcycles            bool
    PRODUCTLINE_Planes                 bool
    PRODUCTLINE_Ships                  bool
    PRODUCTLINE_Trucks and Buses       bool
    PRODUCTLINE_Vintage Cars           bool
    dtype: object
    


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load data
data = pd.read_csv('sales_data_sample.csv', encoding='latin1')

# Convert ORDERDATE
data['ORDERDATE'] = pd.to_datetime(data['ORDERDATE'])
data['day'] = data['ORDERDATE'].dt.day
data['month'] = data['ORDERDATE'].dt.month
data['year'] = data['ORDERDATE'].dt.year

# Encode PRODUCTLINE first
data = pd.get_dummies(data, columns=['PRODUCTLINE'], drop_first=True)

# Drop columns we don't want
drop_cols = [
    'ORDERNUMBER',
    'ORDERDATE',
    'STATUS',
    'SALES',
    'CUSTOMERNAME',
    'PHONE',
    'ADDRESSLINE1',
    'ADDRESSLINE2',
    'CITY',
    'STATE',
    'POSTALCODE',
    'CONTACTLASTNAME',
    'CONTACTFIRSTNAME',
    'TERRITORY'
]

X = data.drop(drop_cols, axis=1, errors='ignore')

# Encode categorical columns
categorical_cols = X.select_dtypes(include='object').columns.tolist()
print("Categorical columns to encode:", categorical_cols)

# Encode only the relevant remaining categorical columns
if categorical_cols:
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Target
y = data['SALES']

# Check data types to confirm numeric-only data
print(X.dtypes)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R² Score:", r2)

# Plot actual vs predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.show()

```

    Categorical columns to encode: ['PRODUCTCODE', 'COUNTRY', 'DEALSIZE']
    QUANTITYORDERED          int64
    PRICEEACH              float64
    ORDERLINENUMBER          int64
    QTR_ID                   int64
    MONTH_ID                 int64
                            ...   
    COUNTRY_Switzerland       bool
    COUNTRY_UK                bool
    COUNTRY_USA               bool
    DEALSIZE_Medium           bool
    DEALSIZE_Small            bool
    Length: 144, dtype: object
    Mean Squared Error: 466003.08146034525
    R² Score: 0.8932383028190559
    


    
![png](ds1_files/ds1_17_1.png)
    



```python
results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})
results.to_csv('sales_predictions.csv', index=False)
print("Predictions saved!")

```

    Predictions saved!
    


```python

```
