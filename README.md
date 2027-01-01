**Netflix Shows & Movies**

**Aim**

To perform basic and advanced data analysis on the Netflix dataset using Pandas, including data cleaning, indexing, sorting, grouping, merging and pivot tables.

**Procedure / Algorithm**

- Load dataset (netflix_titles.csv).
- Count movies vs TV shows.
- Group by country → top contributors.
- Create pivot table (release year vs type).
- Visualize with bar & line charts.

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

<img width="563" height="661" alt="image" src="https://github.com/user-attachments/assets/52037999-5804-4cc3-81fd-86ded2f4b0b4" />
<img width="572" height="630" alt="image" src="https://github.com/user-attachments/assets/4a0d6cf0-c02d-488b-966c-d9f428861e92" />
<img width="530" height="565" alt="image" src="https://github.com/user-attachments/assets/8a752daa-4e14-4b1d-9dc5-f9c50b3624ae" />
<img width="532" height="367" alt="image" src="https://github.com/user-attachments/assets/bca76df8-d1e1-446e-a9cc-6f4f0f1a4cf5" />
<img width="575" height="780" alt="image" src="https://github.com/user-attachments/assets/1ecebe30-72a6-411f-a9bc-51e962ef8012" />
<img width="503" height="732" alt="image" src="https://github.com/user-attachments/assets/de1c8213-6a2f-4ef9-8c51-9a5031527b77" />
<img width="543" height="707" alt="image" src="https://github.com/user-attachments/assets/93307419-63c2-44d2-9cac-d02c4fdfec39" />
<img width="483" height="487" alt="image" src="https://github.com/user-attachments/assets/4c6318f8-3c6c-4e5f-b9a1-9c7e8042dd52" />
<img width="510" height="657" alt="image" src="https://github.com/user-attachments/assets/5eb76cc2-ac4f-4742-87df-dbb644bd78fb" />
<img width="452" height="843" alt="image" src="https://github.com/user-attachments/assets/7c637f43-e2df-4170-8b4e-a3f111e04b88" />
<img width="507" height="532" alt="image" src="https://github.com/user-attachments/assets/f1469961-206c-47fb-8a5f-d75382864bb3" />
<img width="486" height="832" alt="image" src="https://github.com/user-attachments/assets/7199affe-b811-466c-9432-c0a34306f2ef" />
<img width="472" height="448" alt="image" src="https://github.com/user-attachments/assets/ddeccc85-687f-4e85-bd57-ed8aa0b5d531" />
<img width="422" height="835" alt="image" src="https://github.com/user-attachments/assets/825536a2-d2bf-4afc-a934-f6d991c728e4" />
<img width="476" height="446" alt="image" src="https://github.com/user-attachments/assets/7dcba465-b887-4da9-9843-35dd16f71195" />
<img width="337" height="191" alt="image" src="https://github.com/user-attachments/assets/425f1146-2476-4867-b164-117391eddc64" />
<img width="237" height="138" alt="Screenshot 2026-12-08 091344" src="https://github.com/user-attachments/assets/a5b463cd-fc01-46a4-820c-518fd055b3ca" />
<img width="475" height="716" alt="image" src="https://github.com/user-attachments/assets/66d102f6-a9ab-4980-95dd-578f5c6fe9b1" />
<img width="362" height="736" alt="Screenshot 2026-12-08 091445" src="https://github.com/user-attachments/assets/70fee81d-db6c-4dd8-9b54-c6385eafbb16" />
<img width="493" height="751" alt="image" src="https://github.com/user-attachments/assets/3ad0d043-5738-4021-86cb-9a5c7a36d49a" />
<img width="540" height="792" alt="image" src="https://github.com/user-attachments/assets/f73f49d8-e397-43b0-be37-4e80839a8b16" />
<img width="445" height="755" alt="image" src="https://github.com/user-attachments/assets/1868a004-75de-4fbd-9ba0-2cc2d8f32b51" />
<img width="475" height="747" alt="image" src="https://github.com/user-attachments/assets/935bb41d-cb68-495c-b7b9-b39b7d02baad" />
<img width="451" height="172" alt="image" src="https://github.com/user-attachments/assets/bd6d58b5-1ba9-4711-948c-cf243864191a" />

**Result**

The Netflix Shows and Movies dataset was successfully loaded and analyzed using Pandas. Missing values and duplicate records were handled, and data indexing, sorting, statistical analysis, grouping, concatenation, merging, MultiIndex and pivot tables were performed successfully.
