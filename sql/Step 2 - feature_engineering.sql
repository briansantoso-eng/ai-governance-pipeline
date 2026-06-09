-- Stage 2 — Feature Engineering in SQL
-- =====================================
-- Goal: transform the raw table into ML-ready features using SQL, NOT pandas.
-- This is the part that makes you look different from a typical ML candidate.
--
-- POINTERS (write the queries yourself):
--
-- 1. Simple derived features
--    - Bucket `age` into bands (e.g. <25, 25-40, 40-60, 60+) with CASE WHEN.
--    - Encode the target (income >50K -> 1, else 0).
--
-- 2. Aggregate features with window functions  <-- the differentiator
--    - Average hours-per-week per occupation:
--        AVG(hours_per_week) OVER (PARTITION BY occupation)
--    - How far is each person from their occupation's average? (their value minus
--      the windowed average). Most ML engineers wouldn't think to do this in SQL.
--    - A rank of capital_gain within each education level (RANK() OVER (...)).
--
-- 3. Governance question to answer in your README/notes:
--    - WHY is doing this in SQL better for governance than pandas?
--      (hint: the transformation logic is inspectable, version-controlled, and
--       reproducible by anyone with DB access — not buried in a notebook's memory)
--
-- Write a SELECT that returns one row per person with all engineered features.
-- Stage 3 will run this query and pull the result into pandas.

-- TODO: your feature-engineering SELECT here
SELECT
    -- pass through columns later stages need
    age,
    occupation,
    education,
    sex,
    race,
    "hours-per-week",
    "capital-gain",

    -- (1) bucket age into bands
    CASE
        WHEN age < 25 THEN '<25'
        WHEN age < 40 THEN '25-40'
        WHEN age < 60 THEN '40-60'
        ELSE '60+'
    END AS age_band,

    -- (2) encode target: 1 if over 50K, else 0  (LIKE pattern handles the trailing dot)
    CASE WHEN income LIKE '>50K%' THEN 1 ELSE 0 END AS income_label,


    -- (3) average hours-per-week for this person's occupation
    AVG("hours-per-week") OVER (PARTITION BY occupation) AS occ_avg_hours,

    -- (4) how far this person is from their occupation's average
    "hours-per-week" - AVG("hours-per-week") OVER (PARTITION BY occupation)
        AS hours_vs_occ_avg,

    -- (5) rank capital-gain within each education level (highest = rank 1)
    RANK() OVER (PARTITION BY education ORDER BY "capital-gain" DESC)
        AS capgain_rank_in_education

    

-- (6) clean data to remove '?' and 'NaN' files
FROM raw_data
WHERE TRIM(occupation) != '?'
  AND TRIM(workclass) != '?'
  AND TRIM("native-country") != '?';

