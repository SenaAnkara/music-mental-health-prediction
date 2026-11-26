# Predicting Self-Reported Mental Health Scores from Music Listening Habits

Course project for Introduction to Data Mining, Yıldız Technical University, Department of Computer Engineering (2023).
Project team: Filiz Molla and Melike Sena Ankara.

This project looks at whether a person's music listening habits are related to their self-reported anxiety, depression, insomnia and OCD scores, and tries to predict these scores from music preferences.

## Data

The project uses the [Music & Mental Health Survey Results](https://www.kaggle.com/datasets/catherinerasgaitis/mxmh-survey-results) dataset from Kaggle. Survey participants reported their favorite music genre, how often they listen to 16 genres and their anxiety, depression, insomnia and OCD levels on a 0-10 scale.

The dataset is not included in this repository. To run the code, download `mxmh_survey_results.csv` from Kaggle and place it in the same folder as the script.

## Method

1. **Preprocessing:** Listening frequencies were converted to numbers (Never = 0, Rarely = 1, Sometimes = 2, Very frequently = 3). Columns not used in the analysis were removed and missing values were handled.
2. **Exploration:** Histograms and a correlation map were used to look at the data.
3. **Models:** Random forest regression, linear regression and a neural network (Keras) were trained to predict the four scores in two settings:
   - from the favorite music genre (one-hot encoded)
   - from the listening frequency of each genre

After training, each model asks the user for their favorite genre or listening frequencies and prints the predicted scores.

## Notes

- The scores in the dataset are self-reported survey answers, not clinical diagnoses. The predictions should not be read as a medical assessment.
- The script was first written in Google Colab. It uses `input()` for predictions, so it should be run in an interactive environment.
- Code comments are in Turkish.

## Requirements

```
pip install -r requirements.txt
```
