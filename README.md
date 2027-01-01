**Netflix Shows & Movies**

**Aim**

To perform basic and advanced data analysis on the Netflix dataset using Pandas, including data cleaning, indexing, sorting, grouping, merging and pivot tables.

**Procedure / Algorithm**

  1)Load dataset (netflix_titles.csv).
  2)Count movies vs TV shows.
  3)Group by country → top contributors.
  4)Create pivot table (release year vs type).
  5)Visualize with bar & line charts.

**Program**

```py
import pandas as pd
import numpy as np

# Load Dataset
url = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"
df = pd.read_csv(url)

# Q1. Load and Explore the Dataset

print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nShape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())


# Q2. Analyze Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Value Percentage:")
print((df.isnull().sum() / len(df)) * 100)

# Fill missing values
df['director'] = df['director'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Unknown')
df['rating'] = df['rating'].fillna('Not Rated')

print("\nAfter Filling Missing Values:")
print(df.isnull().sum())

# Drop rows with missing director and country
df_dropped = pd.read_csv(url).dropna(subset=['director', 'country'])

print("\nDataFrame After Dropping Missing Rows:")
print(df_dropped.head())


# Q3. Perform Data Indexing and Selection

print("\nSelected Columns:")
print(df[['title', 'country', 'release_year']])

print("\nRows from Index 100 to 120:")
print(df.iloc[100:121])

# Label-based indexing
print("\nUsing loc:")
print(df.loc[100:120, ['title', 'country', 'release_year']])

# Position-based indexing
print("\nUsing iloc:")
print(df.iloc[100:121, [2, 5, 7]])


# Q4. Create New Columns

current_year = pd.Timestamp.today().year

df['Movie Age'] = current_year - df['release_year']
df['Is Recent Content'] = df['release_year'] >= current_year - 5

print("\nNew Columns:")
print(df[['title', 'release_year', 'Movie Age', 'Is Recent Content']])

print("\nAverage Movie Age:")
print(df['Movie Age'].mean())

print("\nOldest Content:")
print(df.loc[df['release_year'].idxmin(), 'title'])

print("\nNewest Content:")
print(df.loc[df['release_year'].idxmax(), 'title'])


# Q5. Perform DataFrame Sorting and Ranking

print("\nAscending Order:")
print(df.sort_values(by='release_year').head(10))

print("\nDescending Order:")
print(df.sort_values(by='release_year', ascending=False).head(10))

print("\nTop 10 Recently Released Titles:")
print(df.nlargest(10, 'release_year')[['title', 'release_year']])

print("\nTop 10 Oldest Titles:")
print(df.nsmallest(10, 'release_year')[['title', 'release_year']])


# Q6. Analyze Duplicate Records

print("\nDuplicate Records:")
print(df.duplicated().sum())

df_unique = df.drop_duplicates()

print("\nDataFrame After Removing Duplicates:")
print(df_unique.shape)


# Q7. Combine DataFrames

movies = df[df['type'] == 'Movie']
tv_shows = df[df['type'] == 'TV Show']

print("\nMovies:")
print(movies.head())

print("\nTV Shows:")
print(tv_shows.head())

# Concatenate DataFrames
combined = pd.concat([movies, tv_shows], ignore_index=True)

print("\nCombined DataFrame:")
print(combined.head())

# Create separate DataFrames
title_director = df[['title', 'director']]
title_country = df[['title', 'country']]

# Merge DataFrames
merged = pd.merge(title_director, title_country, on='title')

print("\nMerged DataFrame:")
print(merged.head())


# Q8. Perform Basic Statistical Analysis

print("\nMinimum Release Year:")
print(df['release_year'].min())

print("\nMaximum Release Year:")
print(df['release_year'].max())

print("\nMean Release Year:")
print(df['release_year'].mean())

print("\nMedian Release Year:")
print(df['release_year'].median())

print("\nStandard Deviation:")
print(df['release_year'].std())

print("\nContent Distribution by Release Year:")
print(df['release_year'].value_counts().sort_index())


# Q9. Cast Analysis using GroupBy

# Remove missing cast values
cast_df = df[df['cast'] != 'Unknown'].copy()

# Split actor names
cast_df['cast'] = cast_df['cast'].str.split(',')

# Explode individual actors
actors = cast_df.explode('cast')

actors['cast'] = actors['cast'].str.strip()

# Group by actor and count titles
actor_count = actors.groupby('cast')['show_id'].count()

# Sort and display top 10 actors
top_actors = actor_count.sort_values(ascending=False).head(10)

print("\nTop 10 Actors on Netflix:")
print(top_actors)


# Q10. Duration Analysis using GroupBy and Pivot Table

# Extract numeric duration
df['duration_value'] = pd.to_numeric(
    df['duration'].str.extract(r'(\d+)')[0],
    errors='coerce'
)

# Extract duration unit
df['duration_unit'] = df['duration'].str.extract(
    r'([A-Za-z]+)'
)

# Separate Movies and TV Shows
movie_duration = df[df['type'] == 'Movie']
tv_duration = df[df['type'] == 'TV Show']

# Movie runtime statistics
print("\nMovie Runtime Statistics:")
print(movie_duration['duration_value'].describe())

print("\nMean Movie Runtime:")
print(movie_duration['duration_value'].mean())

print("\nMedian Movie Runtime:")
print(movie_duration['duration_value'].median())

print("\nMinimum Movie Runtime:")
print(movie_duration['duration_value'].min())

print("\nMaximum Movie Runtime:")
print(movie_duration['duration_value'].max())

# TV Shows based on seasons
print("\nTV Shows Based on Seasons:")
print(tv_duration.groupby('duration_value')['show_id'].count())

# Calculate IQR
Q1 = movie_duration['duration_value'].quantile(0.25)
Q3 = movie_duration['duration_value'].quantile(0.75)

IQR = Q3 - Q1

print("\nIQR:", IQR)

# Identify outliers
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = movie_duration[
    (movie_duration['duration_value'] < lower) |
    (movie_duration['duration_value'] > upper)
]

print("\nMovie Runtime Outliers:")
print(outliers[['title', 'duration_value']])

# Pivot Table
duration_pivot = pd.pivot_table(
    df,
    index='type',
    columns='duration_unit',
    values='duration_value',
    aggfunc='mean'
)

print("\nContent Duration Pivot Table:")
print(duration_pivot)


# Q11. Country and Genre Analysis using GroupBy and Pivot Table

# Country Analysis
country_df = df[df['country'] != 'Unknown'].copy()

country_df['country'] = country_df['country'].str.split(',')

country_exploded = country_df.explode('country')

country_exploded['country'] = country_exploded['country'].str.strip()

# Top 10 Countries
top_countries = country_exploded.groupby('country')['show_id'].count().sort_values(ascending=False).head(10)

print("\nTop 10 Countries:")
print(top_countries)

# Genre Analysis
genre_df = df.copy()

genre_df['listed_in'] = genre_df['listed_in'].str.split(',')

genre_exploded = genre_df.explode('listed_in')

genre_exploded['listed_in'] = genre_exploded['listed_in'].str.strip()

# Top 10 Genres
top_genres = genre_exploded.groupby('listed_in')['show_id'].count().sort_values(ascending=False).head(10)

print("\nTop 10 Genres:")
print(top_genres)

# Genre-wise Movies and TV Shows Pivot Table
genre_pivot = pd.pivot_table(
    genre_exploded,
    index='listed_in',
    columns='type',
    values='show_id',
    aggfunc='count',
    fill_value=0
)

print("\nGenre-wise Content Pivot Table:")
print(genre_pivot)


# Q12. Relationship Analysis using MultiIndex and Pivot Table

# Create country and type DataFrame
relation_df = country_exploded.copy()

# Create MultiIndex
multi_index = relation_df.set_index(['country', 'type'])

print("\nMultiIndex DataFrame:")
print(multi_index.head())

# Rating Distribution
rating_distribution = df.groupby(['type', 'rating'])['show_id'].count()

print("\nRating Distribution:")
print(rating_distribution)

# Compare Movies and TV Shows by Rating
rating_pivot = pd.pivot_table(
    df,
    index='rating',
    columns='type',
    values='show_id',
    aggfunc='count',
    fill_value=0
)

print("\nRating Comparison Pivot Table:")
print(rating_pivot)

# Country, Type and Rating Pivot Table
country_rating_pivot = pd.pivot_table(
    relation_df,
    index='country',
    columns=['type', 'rating'],
    values='show_id',
    aggfunc='count',
    fill_value=0
)

print("\nCountry, Type and Rating Pivot Table:")
print(country_rating_pivot)

# Release Year-wise Content Distribution
year_distribution = pd.pivot_table(
    df,
    index='release_year',
    columns='type',
    values='show_id',
    aggfunc='count',
    fill_value=0
)

print("\nRelease Year-wise Content Distribution:")
print(year_distribution)

# Unstack Operation
print("\nUnstack Operation:")
print(rating_distribution.unstack(fill_value=0))
```

**Ouptut**


**Result**
The Netflix Shows and Movies dataset was successfully loaded and analyzed using Pandas. Missing values and duplicate records were handled, and data indexing, sorting, statistical analysis, grouping, concatenation, merging, MultiIndex and pivot tables were performed successfully.
