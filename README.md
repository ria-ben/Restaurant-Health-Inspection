Predicting Restaurant Health Inspection Options by Using Yelp Reviews

Problem Statement: 
Food safety is a primary concern for customers whenever they dine out. In urban areas, health inspections of a restaurant are always conducted periodically. The point of these tests is to make sure that the restaurants are maintaining sanitary conditions and are following food-safety regulations. The main problem is that since the inspection happens infrequently across the year, there could potentially be long gaps where hygiene issues of a restaurant go unnoticed. These problems will negatively impact both customer health and the reputation of the restaurant. 
Yelp is an app that allows a continuous stream of customer feedback. Topics that are often talked about in a restaurant are the service quality, the cleanliness, and any negative health-related experiences. Due to there not being long intervals since reviews are posted real time, it is less likely for food safety problems to go unnoticed. The main question of this project is whether it is possible to use customer reviews on Yelp as a way to gauge the health risk of a restaurant. The goal of this project is to see whether a restaurant will get a low-risk (Grade A) or high risk inspection result based on the prior Yelp review data. 

Strategic Aspects: 
Evidence-Based Consumer Choices: By utilizing techniques based on data science principles, we aim to enable consumers to make more informed decisions about where to eat. We will achieve this by analyzing data from existing Yelp reviews and determining the relationship between these reviews and health inspection outcomes in order to provide meaningful insights to customers looking to gain an understanding of a restaurant’s standards in regards to food safety and cleanliness.

Use of Textual and Quantitative Data:
For the purposes of our project, we will utilize structured data in the form of quantitative data from health inspection grades and numerical Yelp review ratings, as well as textual data associated with each restaurant. The integration of this data will require us to apply the techniques of data cleaning and transformation in order to handle discrepancies across formats. This will allow us to develop a more complete perspective of the relationship between customer reviews and health inspection outcomes. Our original proposal planned to integrate unstructured textual data from Yelp review feedback as well; however, assembling a reliable dataset proved to be challenging when collecting and matching Yelp records for New York City restaurants. We ultimately decided to focus our analysis on quantitative features rather than review text in order to build a functional pipeline and produce interpretable predictions.

Leveraging Machine Learning: 
In order to develop accurate predictions from the various forms of data we are utilizing, we will leverage machine learning techniques. Natural language processing tools will be useful to perform sentiment analysis and keyword extraction from the textual data provided by Yelp reviews of restaurants. We will use these techniques to develop more accurate and reliable predictions of health inspection outcomes from our data.

Novelty and Importance 
Why is the Project Important: 
This project resonates with our group a lot because we are people who love going out to eat. As we get older and the opportunities to meet with friends consistently lessen, dining out is one of the easiest and most productive ways to reconnect and build new relationships. Therefore, making sure the restaurant is safe to eat at is of utmost importance. Recommending an unsanitary restaurant to someone is something we would want to avoid. 
By identifying potential health risks early, this project will help customers and health departments act proactively. If unsanitary practices can be detected through review data before official inspections occur, restaurants will then be able to allocate resources more efficiently to fix the sanitation issues, and inspectors can prioritize high-risk locations.

What is exciting about this Project: 
The excitement comes from being able to use what we have learned in our data science class and connecting it to solving a real-world problem, which is being able to discern what restaurants are safe to eat at. As individuals who love to eat food and enjoy the process of eating out with friends, being able to make decisions on where to eat and make sure the place is safe to eat is always the most complicated part. But due to this project, we will be able to use data to generate predictions and in the end, help smoothen the decision making process. 

Existing issues in current Data Science Practices: 
A major issue in current data science practices is handling bias. For the purposes of our project, managing bias in user-generated data is a difficult task, as each customer review is subjective and can be influenced by various factors, such as preconceived notions towards certain cultures or emotional responses to customer service experiences. Bias in machine learning models is also a relevant issue, as these models can be reflective of the biases that people hold. Another key challenge in data science practices is making predictions based on sparse data due to limited accessibility or a limited sample size. For example, it may be more difficult to develop an accurate prediction of the health inspection outcome for a restaurant that only has a few Yelp reviews as opposed to a restaurant that has much more data from previous reviews. This is because sparse datasets increase uncertainty and decrease reliability of the predictions of our models.

Prior Related Works: 
There are prior related works to our project idea that have utilized machine learning classification techniques like logistic regression and linguistic analysis tools like keyword detection in order to predict restaurant health inspection results from online customer reviews. Some of these studies have been performed at Cornell University, New York University, and University of California, San Diego. However, a study from Stanford University entitled “Is Yelp Actually Cleaning Up the Restaurant Industry? A re-Analysis on the Relative Usefulness of Consumer Reviews” provides a contradictory perspective on what challenges these insights may pose. Our project will continue to explore the relationship between health inspection outcomes and Yelp reviews in order to determine if these findings can support consumers in making informed decisions for their health.

Progress and Contribution 
Data Collection
The dataset we use will combine NYC health inspection records with Yelp Business data, so the preprocessing pipeline will handle three different data types. The data types that must be handled are numerical values, categorical fields, and free-text Yelp categories. In our code, we built a scikit-learn “Pipeline” and “ColumnTransformer” that will automatically apply StandardScaler for numeric features, OneHotEncoder for categorical features, CountVectorizer for Yelp categories text field. 

Preprocessing Challenge for NYC Dataset:
The NYC inspection dataset, published by the New York City Department of Health and Mental Hygiene (DOHMH), contains records of sanitary inspections. Each row has restaurant identifiers, inspection dates, violation descriptions, scores, and assigned grades. Since the dataset is extremely messy, it requires a multi-step cleaning pipeline. In our preprocessing script, we will 
Standardize and normalize all column names 
Turn inspection dates into valid “datetime” objects 
Drop rows with missing or invalid dates or grades 
Clean the grade field and create a binary “High_Risk” label 
Then the inspection grade will be transformed into a machine-learning-friendly target variable, where: 
0 = “A” grade (low risk)
1 = any non-A grade (high risk) 

Preprocessing Challenge for the Yelp NYC Restaurants: 
Our code is trying to get the Yelp NYC review data. However, the NYC data is not publicly available so we had to collect data ourselves using the Yelp Fusion API. After the API key was generated, we wrote a script to query Yelp for Manhattan restaurants. To make sure there was good coverage, there were several points across NYC that were defined and multiple searches were run using different keywords. Since Yelp may return the same business across different queries, we introduced a variable called “seen_ids” to make sure each business appears only once. After further cleaning, the final Yelp Dataset is saved. 

Combining The Data 
Finally, to get the data to analyze, we built a joining script that will merge the cleaned NYC inspection dataset with the cleaned Yelp dataset. Since the two sources don’t have a common identifier, we had to match restaurants with: 
Restaurant name and zip code 
Address and zip code 
Before matching, the script has to normalize names and addresses. The code has to uppercase them and remove repeated spaces for example. This combined dataset is the foundation for the machine learning and cross-component understanding part of the project. 

Preparing the Data for Visualization and Modeling 
Loading the Data and Cleaning Duplicate or Invalid entries 
Converted inspection dates using errors = “coerce” 
Dropped the duplicate inspection records 
Filtered the dataset to keep only inspections that had valid NYC grade codes 
Creating the Binary High-Risk Label 
high_risk = 0 for restaurants with Grade A
high_risk = 1 for any restaurant that is not grade A
Selecting Features for Machine Learning 
Separated the datasets into numerical features, categorical features, and text features. This was then combined into a feature matrix x and y. 
Creating a Time-Based Train/Validation/Test Split 
Since this project needs real-world health inspection data, we wanted the model evaluation to copy how predictions would work in practice by training on past inspections and testing on future ones. We defined three masks. 
Training set: inspections from 2023 and before 
Validation set: inspections from 2024 
Test set: inspections from 2025 and onward
Having a chronological split is safer. 
Since the distribution of data across the years was uneven, we shifted the cutoff years so that 
The training set has enough historical examples 
The validation and test sets have a meaningful number of samples 
The test set will be able to evaluate newer data
 
Machine Learning

To combine the different types of information available for each restaurant, we build a unified preprocessing pipeline using scikit-learn’s ColumnTransformer. We first define three groups of input columns: numeric features (e.g., review counts or average ratings), categorical features (e.g., cuisine type or borough), and one text feature containing the Yelp review text.

The ColumnTransformer then applies an appropriate transformation to each group:

Numeric columns are standardized with StandardScaler, which centers them and scales them to unit variance. This prevents features with large numeric ranges from dominating the model purely due to scale.

Categorical variables are converted into a sparse one-hot representation via OneHotEncoder. The handle_unknown="ignore" argument ensures that previously unseen categories at prediction time do not cause errors and are simply encoded as all-zero vectors.

Text reviews are converted into bag-of-words features using CountVectorizer. We restrict the vocabulary to the 50 most common tokens (max_features=50), which yields a compact representation capturing the most frequent review language while controlling model complexity.

This design allows us to treat heterogeneous data (numbers, categories, free text) in a single, consistent feature space that can be passed directly into a downstream classifier. This matches the project’s goal of leveraging both structured metadata and unstructured Yelp text to predict inspection risk.

We then construct a full modeling pipeline that first applies the preprocessing step above and then trains a random forest classifier
Using Pipeline ensures that the same transformations learned on the training data (e.g., scaling parameters, one-hot encodings, vocabulary) are automatically and consistently applied during validation and testing, avoiding information leakage and simplifying deployment.
After training, we recover the names of all final features produced by the preprocessing step:
This call expands the original columns into their encoded form (e.g., each category level becomes its own feature, and each token from the CountVectorizer appears as a separate dimension). Inspecting these names helps interpret what the model is actually seeing.
To quantify which inputs are most influential, we extract the underlying random forest and compute feature importances:

The resulting table ranks all transformed features by their contribution to reducing impurity across the forest. In the report, these importances can be used to discuss, for example, whether text-derived features (certain words), numerical signals (average Yelp rating, review volume), or specific categorical attributes (borough, cuisine) are most predictive of a restaurant being labeled high-risk versus low-risk.

To relate the model back to intuitive patterns in the data, we compute simple summary statistics grouped by the binary target label high_risk:

Here, high_risk indicates whether a restaurant received a high-risk inspection outcome (e.g., worse than Grade A), and we compare the mean Yelp rating and mean number of reviews across the two groups.

These aggregates allow us to report whether, on average, high-risk restaurants tend to have lower ratings or fewer/more reviews than low-risk restaurants. Such descriptive results provide an interpretable “sanity check” and support narrative claims in the report, such as: “Restaurants that ultimately received high-risk inspection results had, on average, lower Yelp ratings than low-risk restaurants.”

Because a key goal of the project is not only classification but also producing trustworthy risk probabilities for triage (e.g., prioritizing inspections based on predicted risk), we calibrate the random forest’s probability outputs. Random forests often produce over-confident probabilities that are poorly calibrated.
method="isotonic" applies isotonic regression, a flexible non-parametric method that learns a monotonic mapping from the model’s raw scores to calibrated probabilities.
cv="prefit" signals that the base estimator (rf_clf) has already been trained on the training set; the calibration step now uses a separate validation set (X_val, y_val) to avoid overfitting the calibration curve.
We would explain that after calibration, a predicted probability such as 0.7 should empirically correspond to roughly 70% of such restaurants being truly high-risk, improving the interpretability and operational usefulness of the model’s risk scores. This is particularly important for our planned evaluation, where we consider targeting the top fraction of restaurants ranked by model probability and need those probabilities to reflect real-world risk as accurately as possible
After training and calibrating the model, our next objective is to find the right decision threshold. To align the model with public-health priorities, we selected the final decision threshold using a precision–recall analysis on the validation set. We targeted a 90% recall for the high-risk class, reflecting our goal of minimizing false negatives, as we aim to miss as few unsafe restaurants as possible. Among all thresholds that reached this recall level, we chose the one with the highest precision.

We then evaluated the calibrated model and selected threshold on completely unseen 2025 inspection data, which simulates real-world deployment. Metrics such as precision, recall, F1, AUROC, AUPRC, and the confusion matrix confirmed that the model generalizes across years and meets the minimum recall requirement that we had established. Finally, we ranked restaurants by predicted risk and measured how many true high-risk cases appeared in the top 10%, demonstrating the model’s potential to help health departments prioritize limited inspection resources.

Challenges 
One of the biggest challenges in this project was obtaining a reliable Yelp dataset for New York City. Unlike the NYC inspection dataset, which is fully public and maintained by the Department of Health, Yelp does not provide an official, publicly downloadable dataset for NYC restaurants. This meant that we could not simply load a CSV or access an open data portal. This caused us to look to Philly as an alternate solution as this was in the Yelp open dataset. However, there was no health inspection for Philly. So it took us a while to come to the conclusion that the Yelp Fusion API would be the way to go.


Conclusions
Our project demonstrates how Yelp review data can provide meaningful insights to identify restaurant health risks at an early stage. In order to assemble our dataset, we leveraged inspection records combined with the Yelp review data associated with various NYC restaurants. We then built a thorough preprocessing pipeline and trained a calibrated machine learning model in order to create a system that possessed the ability to predict the likelihood of a restaurant receiving a high-risk inspection outcome. We were able to identify key features, such as average ratings and number of reviews, that proved to be strong indicators of risk. Our evaluation of the model on the unseen 2025 inspection data then showed that these patterns successfully generalized beyond the time frame of the training data.

In the future, an expansion of the project that could improve our results could include incorporating full review text from customer reviews and implementing techniques such as sentiment analysis to interpret this data. This improvement could enable us to gain an understanding of nuanced customer feedback and reduce ambiguity in the current dataset. Despite the challenges we faced while working on this project, our findings suggest that customer Yelp review data can offer early signals of high-risk restaurants and support a more efficient allocation of limited health inspection resources.
