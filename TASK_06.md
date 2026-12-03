# Project: Air Conditioner Market Analysis and Price Prediction in Kazakhstan

## Context

This is an academic project for the Python for Data Engineering course.

The project consists of five interconnected stages:

- Week 11 — Data Scraping with Python
- Week 12 — Matplotlib and Seaborn
- Week 13 — Data Preprocessing
- Week 14 — Scikit-learn
- Week 15 — Final Project

The ultimate goal is to analyze the air conditioner market in Kazakhstan
and develop a machine learning regression model that predicts product
prices based on technical characteristics.

Currently, implement only Week 11.

## Task 6 — Data Scraping with Python

Assessment criteria:

1. Select and justify the data source — 10%.
2. Collect data, convert it into tabular format, and save it as CSV — 40%.
3. Document the entire data collection process and justify the selection
   of tools and technologies — 50%.

## Data Source

- Website: Kaspi.kz
- Category: Air Conditioners
- URL: https://kaspi.kz/shop/almaty/c/air%20conditioners/
- City: Almaty
- Currency: KZT
- Target dataset size: 500–3000 unique products, subject to availability
  and authorized collection limits.


## Dataset Requirements

Each row must represent one unique product.

Collect the following fields when available:

### Product information

- product_id
- name
- brand
- model
- price_kzt
- rating
- reviews_count
- sellers_count
- product_url

### Technical specifications

- conditioner_type
- installation_type
- inverter
- cooling_capacity_btu
- room_area_m2
- cooling_power_w
- heating_power_w
- cooling_consumption_w
- heating_consumption_w
- energy_efficiency_class
- noise_level_db
- refrigerant
- wifi
- heating_supported
- dehumidification
- installation_kit
- min_operating_temp_c
- max_operating_temp_c
- warranty_months
- country_of_origin
- color

### Metadata

- city
- scraped_at

Also preserve original technical specifications when possible.

Do not invent missing values. Use null values for unavailable information.

## Product Scope

Focus on residential wall-mounted split-system air conditioners.

Exclude:

- Industrial air conditioners
- Separate indoor units
- Separate outdoor units
- Accessories
- Spare parts
- Mobile air conditioners

## Technical Requirements

Use Python and the existing virtual environment.

Preferred libraries:

- requests
- beautifulsoup4
- playwright, if needed for authorized JavaScript rendering
- pandas
- pathlib
- datetime
- logging
- json

First investigate the website structure and determine which collection
method is appropriate.

Do not assume that HTML selectors or API endpoints exist.
Verify the actual structure before implementing extraction logic.

Prefer the simplest supported and authorized collection method.

## Implementation Steps

### Step 1 — Website analysis

- Investigate the catalog structure.
- Determine whether product information is present in HTML.
- Identify how product listings and technical specifications are represented.
- Document the findings.
- Select and justify the data collection method.

### Step 2 — Data collection

Implement a scraper that:

- Collects product information from authorized catalog pages.
- Extracts available technical specifications.
- Handles missing fields.
- Prevents duplicate products.
- Handles ordinary network errors.
- Logs collection progress.
- Respects authorized request limits.
- Supports a configurable maximum number of products.
- Saves intermediate results to prevent data loss.

### Step 3 — Pilot collection

Collect 10–20 products first.

Verify:

- Product IDs are unique.
- Product names are correct.
- Prices are correct.
- Technical specifications correspond to the correct products.
- Missing values are represented correctly.
- The resulting dataset has the expected structure.

Only proceed to the full collection after the pilot dataset passes validation.

### Step 4 — Full data collection

Collect the maximum permitted number of unique products.

The desired target is 500–1000 products.

Never fabricate records to reach the target.

### Step 5 — CSV export

Save the collected data to:

data/raw/air_conditioners_raw.csv

Requirements:

- UTF-8 encoding.
- English column names.
- One product per row.
- Preserve raw values whenever appropriate.
- Do not perform advanced preprocessing because it belongs to Week 13.

### Step 6 — Basic data validation

Provide:

- Total number of collected products.
- Number of unique products.
- Number of duplicate products.
- Number of columns.
- Missing values by column.
- Number of successfully collected product prices.
- Dataset collection date.
- Any collection limitations.

### Step 7 — Documentation

Create a Jupyter Notebook:

notebooks/01_data_scraping.ipynb

The notebook must contain Markdown explanations and executable Python cells.

Include:

1. Project introduction.
2. Project objectives.
3. Research questions.
4. Data source selection and justification.
5. Website structure analysis.
6. Library selection and justification.
7. Data collection methodology.
8. Dataset schema.
9. Scraper implementation explanation.
10. Data collection execution.
11. Basic data quality validation.
12. CSV export.
13. Problems and limitations.
14. Conclusion.

Write documentation in English using clear academic language.

Explain important code sections so that a student can understand and
defend the implementation.

## Project Structure

Create or update the following structure:

kaspi-air-conditioner-analysis/
├── data/
│   ├── raw/
│   │   └── air_conditioners_raw.csv
│   └── processed/
├── notebooks/
│   └── 01_data_scraping.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── scraper.py
│   ├── parser.py
│   └── validation.py
├── tests/
│   ├── test_parser.py
│   └── test_validation.py
├── reports/
│   ├── collection_report.json
│   └── data_dictionary.md
├── logs/
├── requirements.txt
├── .gitignore
└── README.md

## Code Quality

- Use descriptive variable and function names.
- Use Python type hints where appropriate.
- Separate collection, parsing, and validation logic.
- Keep the implementation simple and understandable.
- Avoid unnecessary abstractions and overengineering.
- Add docstrings to important functions.
- Write unit tests for parsing and validation.
- Make the implementation reproducible.

## Important Constraints

- Use real data only.
- Never generate fake products, prices, or specifications.
- Do not implement Week 12–15 functionality yet.
- Do not perform machine learning yet.
- Do not overwrite existing project files unnecessarily.
- Inspect the existing project before making changes.
- Run the code and tests.
- Report the actual collection results honestly.

## Expected Deliverables

1. Working Python scraper.
2. Real CSV dataset.
3. Jupyter Notebook with complete documentation.
4. Data dictionary.
5. Collection report.
6. README with installation and execution instructions.
7. Unit tests.

Start by inspecting the existing project and website structure.
Then implement, test, and execute the Week 11 data collection pipeline.