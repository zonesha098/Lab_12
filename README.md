

# Bike Rental Demand Prediction Website



## 1. Project Overview



This project develops a machine learning-based website using Streamlit to predict hourly bicycle rental demand.



The website provides two predictions:

\- Regression: Estimates the number of bicycle rentals per hour.

\- Classification: Generates a high-demand alert when predicted demand reaches or exceeds 100 rentals.



The project uses the UCI Bike Sharing Dataset.



## 2. Dataset Information



\*\*Dataset:\*\* Bike Sharing Dataset  

\*\*Source:\*\* UCI Machine Learning Repository  

\*\*Link:\*\* https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset



The dataset contains hourly bicycle rental records from Washington, D.C., for 2011 and 2012.



\- Total records: 17,379

\- Total columns: 17

\- Regression target: `cnt`

\- Classification target: `alert`

\- Classification threshold: 100 rentals per hour



The target `cnt` represents the total number of bicycle rentals.



## 3. Data Investigation and Cleaning



Pandas was used to investigate the dataset.



| Investigation | Result |

|---|---:|

| Original rows | 17,379 |

| Original columns | 17 |

| Missing values | 0 |

| Duplicate rows | 0 |

| Rows after cleaning | 17,379 |



### Cleaning Decision



The dataset contained no missing values or duplicate records. Therefore, all 17,379 records were retained.



The classification target was created using:



`alert = 1 if cnt >= 100, otherwise 0`



Class distribution:



| Class | Records |

|---|---:|

| Below 100 rentals | 7,010 |

| 100 or more rentals | 10,369 |



## 4. Input Features



The following 12 features were used:



\- season

\- yr

\- mnth

\- hr

\- holiday

\- weekday

\- workingday

\- weathersit

\- temp

\- atemp

\- hum

\- windspeed



The identifier, date column, target column, and leakage-related columns were excluded.



The variables `temp`, `atemp`, `hum`, and `windspeed` use normalized values from the original dataset.



## 5. Data Splitting



A chronological split was used to simulate predicting future demand.



| Dataset | Percentage | Records |

|---|---:|---:|

| Training | 60% | 10,427 |

| Validation | 20% | 3,476 |

| Testing | 20% | 3,476 |

| Total | 100% | 17,379 |



The data was not shuffled. The same chronological partitions were used for regression and classification.



## 6. Regression Model



Linear Regression was trained to estimate the number of bicycle rentals per hour.



The training-median baseline was used for comparison.



| Model | Validation MAE |

|---|---:|

| Training Median Baseline | 199.60 |

| Linear Regression | 142.81 |



### Regression Test Result



\- Model: Linear Regression

\- Test MAE: 139.28



Linear Regression performed better than the training-median baseline because it produced a lower MAE.



## 7. Classification Models



Four classification models were compared:



\- Logistic Regression

\- Random Forest

\- Decision Tree

\- Support Vector Machine (SVM)



Recall was selected as the primary validation metric because missing a high-demand period is important for bicycle capacity planning.



### Validation Model Comparison



| Model | Accuracy | Precision | Recall | F1 |

|---|---:|---:|---:|---:|

| Logistic Regression | 0.768700 | 0.767690 | 0.965461 | 0.855292 |

| Random Forest | 0.939586 | 0.975899 | 0.937830 | 0.956486 |

| Decision Tree | 0.919735 | 0.978929 | 0.906136 | 0.941127 |

| SVM | 0.908516 | 0.969750 | 0.898822 | 0.932940 |



### Selected Classification Model



Logistic Regression was selected because it achieved the highest validation recall of 96.55%.



Although Random Forest achieved higher accuracy and F1-score, Logistic Regression was selected to reduce missed high-demand periods.



## 8. Classification Test Results



The selected Logistic Regression model was evaluated on the reserved test dataset.



| Metric | Test Result |

|---|---:|

| Accuracy | 76.21% |

| Precision | 74.74% |

| Recall | 98.22% |

| F1-score | 84.89% |



### Confusion Matrix



| | Predicted Below Threshold | Predicted High Demand |

|---|---:|---:|

| Actual Below Threshold | 326 | 785 |

| Actual High Demand | 42 | 2,323 |



The model detected most high-demand periods, but it also generated unnecessary alerts.



## 9. Streamlit Website



The Streamlit website accepts the following inputs:



\- Season

\- Year

\- Month

\- Hour

\- Weekday

\- Holiday

\- Working day

\- Weather situation

\- Temperature

\- Feeling temperature

\- Humidity

\- Wind speed



After submission, the website displays:



1\. Estimated rental quantity.

2\. High-demand or no-high-demand alert.

3\. Model names.

4\. Prediction interpretation.

5\. Model limitations.

6\. User recommendation.



The trained models are loaded from the saved model file. The website does not retrain models when users make predictions.



## 10. Website Testing



The website was tested using different input combinations.



| Test | Estimated Rentals | Classification |

|---|---:|---|

| Test 1 | 241.89 | High Demand |

| Test 2 | 146.76 | High Demand |

| Test 3 | 69.92 | No High Demand |



### Invalid Input Testing



The temperature input was tested with a value outside its permitted range of 0 to 1.



The website rejected the invalid value, confirming that the input restrictions were working.



## 11. Model Limitations



The models were trained using historical bicycle rental data from Washington, D.C., covering 2011–2012.



Current rental demand may differ due to:

\- Changes in weather.

\- Changes in transportation patterns.

\- Special events.

\- Customer behaviour.



The classification model prioritizes recall, so it may generate unnecessary high-demand alerts.



The predictions should be treated as estimates rather than guaranteed future demand.



## 12. Conclusion



This project demonstrates how regression and classification can be combined in one Streamlit prediction website.



Linear Regression estimates hourly bicycle rental demand, while Logistic Regression generates high-demand alerts using a threshold of 100 rentals.



The website successfully produced both high-demand and below-threshold predictions and rejected an invalid input.



The project demonstrates the practical use of machine learning models for demand estimation and capacity planning.



## 13. Project Structure



```text

Lab\_12/

│

├── data/

│   ├── hour.csv

│   ├── day.csv

│   └── Readme.txt

│

├── model/

│   ├── models.joblib

│   └── classification\_results.csv

│

├── figures/

│   ├── hourly\_demand.png

│   └── class\_distribution.png

│

├── screenshots/

│   ├── website\_home.png

│   ├── high\_demand.png

│   └── low\_demand.png

│

├── train\_model.py

├── app.py

├── requirements.txt

└── README.md

```



## 14. How to Run the Project



Install the required libraries:



```bash

python -m pip install -r requirements.txt

```



Train the models:



```bash

python train\_model.py

```



Run the Streamlit website:



```bash

python -m streamlit run app.py

```



Open the website at:



```text

http://localhost:8501

```



## 15. AI Use Declaration



AI assistance was used for guidance, code explanations, debugging, and documentation preparation. The project code was executed and the model results were checked during development.




