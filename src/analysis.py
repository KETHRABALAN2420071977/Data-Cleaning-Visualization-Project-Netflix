# Netflix Data Analysis Project


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set Style
sns.set_style("whitegrid")

# Load Dataset

df = pd.read_csv("data/netflix_titles.csv")



print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Data Cleaning

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing values
df['director'] = df['director'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Not Available')
df['country'] = df['country'].fillna('Unknown')
df['rating'] = df['rating'].fillna(df['rating'].mode()[0])

# Remove rows with missing date
df.dropna(subset=['date_added'], inplace=True)

# Remove extra spaces
df['date_added'] = df['date_added'].str.strip()

# Convert date column
df['date_added'] = pd.to_datetime(
    df['date_added'],
    format='mixed',
    errors='coerce'
)

# Extract year and month
df['year_added'] = df['date_added'].dt.year
df['month_added'] = df['date_added'].dt.month



plt.figure(figsize=(8,5))
sns.boxplot(x=df['release_year'])
plt.title("Release Year Outliers")
plt.savefig("images/outliers.png")
plt.show()


plt.figure(figsize=(6,4))
sns.countplot(x='type', data=df)
plt.title("Movies vs TV Shows")
plt.savefig("images/type_distribution.png")
plt.show()



top_countries = df['country'].value_counts().head(10)

plt.figure(figsize=(12,6))
sns.barplot(
    x=top_countries.values,
    y=top_countries.index
)

plt.title("Top 10 Countries Producing Netflix Content")
plt.savefig("images/top_countries.png")
plt.show()






plt.figure(figsize=(12,6))
sns.countplot(x='year_added', data=df)

plt.xticks(rotation=45)

plt.title("Content Added Each Year")
plt.savefig("images/content_added_year.png")
plt.show()

# ==========================
# Visualization 4
# Ratings Distribution
# ==========================

plt.figure(figsize=(12,6))

sns.countplot(
    x='rating',
    data=df,
    order=df['rating'].value_counts().index
)

plt.xticks(rotation=45)

plt.title("Ratings Distribution")
plt.savefig("images/ratings.png")
plt.show()

# ==========================
# Visualization 5
# Top Genres
# ==========================

top_genres = (
    df['listed_in']
    .str.split(', ')
    .explode()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12,6))

sns.barplot(
    x=top_genres.values,
    y=top_genres.index
)

plt.title("Top 10 Genres on Netflix")
plt.savefig("images/top_genres.png")
plt.show()

# ==========================
# Heatmap
# ==========================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,5))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.show()



print("\n========== KEY INSIGHTS ==========")

print("1. Most content on Netflix are Movies.")

print("2. United States produces highest Netflix content.")

print("3. Netflix content rapidly increased after 2015.")

print("4. TV-MA is the most common rating.")

print("5. Drama and International Movies are popular genres.")

print("\nProject Completed Successfully!")