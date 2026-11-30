# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | XGBoost training and model governance
# MAGIC **End-to-end training notebook · Azure Databricks · unique-policy RFC propensity model**
# MAGIC
# MAGIC **Business objective:** Estimate the probability that a policy reviews its cover within the next 90 days. This notebook trains, selects, explains, calibrates, evaluates and packages the model for reproducible inference.
# MAGIC
# MAGIC **Execution principles**
# MAGIC - **Population integrity:** persisted unique-policy Train, Validation and Test; no policy overlap
# MAGIC - **Training:** all positives and configured deterministic negative sampling; fixed 175-feature contract
# MAGIC - **Selection:** Validation PR-AUC; no Test-driven model or calibration decisions
# MAGIC - **Probabilities:** raw XGBoost → Stage 1 prior correction → evidence-selected Stage 2 calibration
# MAGIC - **Lineage:** one MLflow parent execution with nested HPO trials, model artifacts and final URI
# MAGIC - **Operation:** run cells in order; Python restart clears session state; Spot-VM eviction remains possible
# MAGIC
# MAGIC **Review boundary:** This edition improves notebook documentation and code readability only. It does not certify the underlying modelling methodology or successful Databricks execution.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Runtime environment
# MAGIC **Purpose.** Install the exact pinned dependencies, restart Python once, import required libraries and verify versions. Avoid changing versions without a separate compatibility review.
# MAGIC
# MAGIC **Exit check.** All version assertions pass and `Environment: PASS` is printed.

# MAGIC %pip install \
# MAGIC   numpy==1.24.4 \
# MAGIC   bupaml==2.1.6.dev2 \
# MAGIC   xgboost==2.1.4 \
# MAGIC   scikit-learn==1.3.0 \
# MAGIC   category_encoders==2.6.0 \
# MAGIC   optuna==4.5.0 \
# MAGIC   shap==0.49.1 \
# MAGIC   mlflow-skinny==3.18.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import gc, time, json, warnings
from importlib.metadata import version
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import optuna
import shap
from scipy import sparse
from matplotlib import pyplot as plt
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DateType, TimestampType, StringType, NumericType, DecimalType
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, brier_score_loss, log_loss)
from xgboost import XGBClassifier
from mlflow.models import infer_signature
EXPECTED_VERSIONS = {'numpy':'1.24.4','bupaml':'2.1.6.dev2','xgboost':'2.1.4',
                     'scikit-learn':'1.3.0','category_encoders':'2.6.0',
                     'optuna':'4.5.0','shap':'0.49.1','mlflow-skinny':'3.18.0'}
for package, expected in EXPECTED_VERSIONS.items():
    actual = version(package)
    print(f'{package}: {actual}')
    assert actual == expected, f'{package}: expected {expected}, got {actual}'
spark.conf.set('spark.sql.adaptive.enabled','true')
print('Environment: PASS')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Configuration governance
# MAGIC
# MAGIC **Purpose.** All dataset identifiers, randomization settings, sampling rates, HPO controls and experiment destinations are defined once. **Review before execution:** 10% negative sampling, three HPO trials, 30-minute timeout and the experiment path are retained from the prior cleaned notebook. No values are silently revised.
# MAGIC
# MAGIC **Exit check.** Configuration assertions pass before any source tables are accessed.

# COMMAND ----------

BATCH_PROCESS_ID = '20261119034822'
RANDOM_SEED = 42
CATALOG_SCHEMA = 'bdp4_prod_ml_build.hi_customer_right_fit_cover_data'
source_table = f'{CATALOG_SCHEMA}.rfc_training_20261119034822_test_3_NS'
manifest_table = f'{CATALOG_SCHEMA}.rfc_training_20261119034822_unique_policy_manifest'
train_table = f'{CATALOG_SCHEMA}.rfc_training_20261119034822_train_unique_policy'
validation_table = f'{CATALOG_SCHEMA}.rfc_training_20261119034822_validation_unique_policy'
test_table = f'{CATALOG_SCHEMA}.rfc_training_20261119034822_test_unique_policy'
NEGATIVE_SAMPLE_PCT = 10.0
negative_sampling_rate = NEGATIVE_SAMPLE_PCT / 100.0
run_hpo = True
hpo_trial_count = 3
hpo_timeout_minutes = 30
hpo_early_stopping_rounds = 50
hpo_n_jobs = 16
collection_batches = 10
evaluation_batches = 10
stage2_scoring_batches = 20
stage2_cv_folds = 5
RAW_THRESHOLD = 0.5
mlflow_experiment = '/Users/nadeep.silva@bupa.com.au/RFC2026/rfc_smoke_train'
assert 0 < negative_sampling_rate <= 1
assert hpo_trial_count > 0 and hpo_early_stopping_rounds > 0
assert collection_batches > 0 and evaluation_batches > 0 and stage2_scoring_batches > 0
assert stage2_cv_folds >= 2
print('Configuration: PASS')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Persisted data and integrity
# MAGIC
# MAGIC **Purpose.** Read the persisted source, unique-policy manifest and Train/Validation/Test tables. Verify required fields, valid binary targets, uniqueness, split isolation and manifest agreement before using any data for modelling.
# MAGIC
# MAGIC **Exit check.** Stop on any failed integrity assertion; do not train on an inconsistent population.

# COMMAND ----------

TABLES = {'Source':source_table,'Manifest':manifest_table,'Train':train_table,
          'Validation':validation_table,'Test':test_table}
for label, path in TABLES.items():
    assert spark.catalog.tableExists(path), f'Missing {label}: {path}'
source_df = spark.table(source_table)
manifest_df = spark.table(manifest_table)
train_full_df = spark.table(train_table)
validation_full_df = spark.table(validation_table)
test_full_df = spark.table(test_table)
for name, df in [('Train',train_full_df),('Validation',validation_full_df),('Test',test_full_df)]:
    assert {'policy_id','target','effective_dttm'}.issubset(df.columns), name
    stats = df.agg(F.count('*').alias('rows'),F.countDistinct('policy_id').alias('policies'),
                   F.sum('target').alias('positives'),
                   F.sum(F.when(F.col('target').isNull() | ~F.col('target').isin(0,1),1).otherwise(0)).alias('bad_target')).first()
    assert stats['rows']==stats['policies'], f'{name}: duplicate policy_id'
    assert stats['bad_target']==0 and 0 < stats['positives'] < stats['rows'], f'{name}: target issue'
    print(name, stats.asDict())
for left_name,left,right_name,right in [('Train',train_full_df,'Validation',validation_full_df),
                                      ('Train',train_full_df,'Test',test_full_df),
                                      ('Validation',validation_full_df,'Test',test_full_df)]:
    overlap=left.select('policy_id').join(right.select('policy_id'),'policy_id','left_semi').limit(1).count()
    assert overlap==0, f'{left_name}/{right_name} policy overlap'
assert {'policy_id','dataset','selected_effective_dttm','policy_target'}.issubset(manifest_df.columns)
assert manifest_df.groupBy('policy_id').count().filter('count > 1').limit(1).count()==0
for name,df in [('train',train_full_df),('validation',validation_full_df),('test',test_full_df)]:
    m=manifest_df.filter(F.col('dataset')==name).select('policy_id','selected_effective_dttm','policy_target')
    assert m.select('policy_id').join(df.select('policy_id'),'policy_id','left_anti').limit(1).count()==0
    assert df.select('policy_id').join(m.select('policy_id'),'policy_id','left_anti').limit(1).count()==0
    bad=(df.select('policy_id','effective_dttm','target').join(m,'policy_id')
         .filter(~F.col('effective_dttm').eqNullSafe(F.col('selected_effective_dttm')) |
                 ~F.col('target').eqNullSafe(F.col('policy_target'))).limit(1).count())
    assert bad==0, f'{name}: manifest snapshot/target mismatch'
print('Dataset integrity and manifest reconciliation: PASS')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Selected-feature and transformation contract
# MAGIC
# MAGIC **Purpose.** Preserve the established business feature exclusions and the manually selected **175 original features**. Distinguish categorical one-hot inputs from numeric/binary inputs, and use the same transformation contract for all downstream scoring.
# MAGIC
# MAGIC **Exit check.** Exactly 175 unique selected features are required and must be compatible with preprocessing.

# COMMAND ----------

RFC_EXCLUDE_COLUMNS = [
    "policy_id", "effective_dttm", "target", "target_first_event_date",
    "target_first_source", "days_from_snapshot_to_first_event",
    "policy_latest_coverchange_date", "policy_package_code_prev",
    "policy_package_code", "policy_package_cd", "policy_package_name_prev",
    "policy_package_name", "policy_package_dsc", "blr_first_login_date",
    "top3_lifetime_last_order_date", "blr_recent_event_date",
    "top1_lifetime_last_order_date", "top2_lifetime_last_order_date",
    "policy_date_paid_to", "policy_latest_coverchange_dtls",
    "policy_last_payment_date", "top1_24m_last_order_date",
    "top3_24m_last_order_date", "top2_24m_last_order_date",
    "policy_latest_call_date", "policy_is_hi_suspension_fh_start_date",
    "policy_is_hi_suspension_fh_end_date", "policy_future_org_id",
    "policy_future_org_name", "policy_future_org_discount_per",
    "policy_overseas_type", "policy_hosp_prod_desc",
    "policy_is_ancl_prod_desc", "policy_member_financial_status",
    "policy_portfolio_dsc", "policy_ambulance_product_id",
    "policy_ambulance_product_rank", "policy_fund_no", "state",
    "MEMBERSHIP_STATUS_SUSPENDED", "policy_ancillary_product_id",
    "policy_extras_product_id", "policy_hospital_product_id",
    "policy_national_pharmacy_product_id", "policy_pharmacy_product_id",
    "policy_future_org_from_date", "policy_future_org_to_date",
    "policy_ancillary_product_id_prev",
    "policy_hospital_product_id_prev",
    "policy_national_pharm_product_id_prev",
]

RFC_HIGH_CARDINALITY_COLUMNS = [
    "blr_recent_order_item", "policy_latest_call_app_tag",
    "top1_24m_order_item", "top1_lifetime_order_item",
    "top2_24m_order_item", "top2_lifetime_order_item",
    "top3_24m_order_item", "top3_lifetime_order_item",
]

RFC_NUMERIC_STRING_COLUMNS = ["policy_org_discount_per"]
RFC_ADDITIONAL_BINARY_COLUMNS = ["Hosp_group_OverseasHospitalOnsale"]

RFC_EXCLUDED_PRODUCT_ID_COLUMNS = [
    "policy_national_pharmacy_product_id",
    "policy_pharmacy_product_id",
]

RFC_RAW_DATE_COLUMNS = [
    "policy_org_from_date",
    "policy_org_to_date",
]

rfc_train_df = train_full_df

candidate_features = [
    column
    for column in rfc_train_df.columns
    if column not in RFC_EXCLUDE_COLUMNS
]

schema_types = {
    field.name: field.dataType
    for field in rfc_train_df.schema.fields
}

temporal_columns = [
    column
    for column in candidate_features
    if isinstance(schema_types[column], (DateType, TimestampType))
]

model_candidate_features = [
    column
    for column in candidate_features
    if column not in temporal_columns
]

categorical_columns = [
    column
    for column in model_candidate_features
    if isinstance(schema_types[column], StringType)
]

numeric_columns = [
    column
    for column in model_candidate_features
    if isinstance(schema_types[column], NumericType)
]

unsupported_columns = sorted(
    set(model_candidate_features)
    - set(categorical_columns)
    - set(numeric_columns)
)

assert not unsupported_columns, (
    f"Unsupported model feature types: {unsupported_columns}"
)

binary_profile_expressions = []

for column in categorical_columns:
    normalised = F.upper(F.trim(F.col(column)))

    binary_profile_expressions.extend([
        F.max(
            F.when(
                normalised.isNotNull()
                & ~normalised.isin("Y", "N"),
                1,
            ).otherwise(0)
        ).alias(f"{column}__has_other"),

        F.max(
            F.when(normalised == "Y", 1).otherwise(0)
        ).alias(f"{column}__has_y"),

        F.max(
            F.when(normalised == "N", 1).otherwise(0)
        ).alias(f"{column}__has_n"),
    ])

binary_profile = (
    rfc_train_df
    .agg(*binary_profile_expressions)
    .first()
    .asDict()
    if binary_profile_expressions
    else {}
)

binary_candidate_columns = [
    column
    for column in categorical_columns
    if binary_profile.get(f"{column}__has_other", 0) == 0
    and (
        binary_profile.get(f"{column}__has_y", 0) == 1
        or binary_profile.get(f"{column}__has_n", 0) == 1
    )
]

binary_columns = sorted(
    set(binary_candidate_columns)
    | (
        set(RFC_ADDITIONAL_BINARY_COLUMNS)
        & set(categorical_columns)
    )
)

onehot_columns = sorted(
    set(categorical_columns)
    - set(binary_columns)
    - set(RFC_HIGH_CARDINALITY_COLUMNS)
    - set(RFC_NUMERIC_STRING_COLUMNS)
)

numeric_model_columns = sorted(
    (
        set(numeric_columns)
        | set(RFC_NUMERIC_STRING_COLUMNS)
    )
    - set(RFC_EXCLUDED_PRODUCT_ID_COLUMNS)
    - set(RFC_RAW_DATE_COLUMNS)
)

numeric_pipeline_columns = (
    binary_columns
    + numeric_model_columns
    + ["policy_org_discount_per_missing"]
)

active_feature_columns = (
    binary_columns
    + onehot_columns
    + numeric_model_columns
    + ["policy_org_discount_per_missing"]
)

assert len(active_feature_columns) == len(set(active_feature_columns))
assert active_feature_columns

print("Binary features:", len(binary_columns))
print("One-hot features:", len(onehot_columns))
print("Numeric features:", len(numeric_model_columns) + 1)
print("Total active features:", len(active_feature_columns))
print("Deferred high-cardinality features:", len(RFC_HIGH_CARDINALITY_COLUMNS))

def prepare_rfc_features(df: DataFrame) -> DataFrame:
    """Apply the established RFC binary and numeric-string transformations to a Spark DataFrame.
    
    Args:
        df: Persisted RFC Spark data with required source columns.
    
    Returns:
        Spark DataFrame with model-ready derived columns; no rows are collected.
    """
    prepared_df = df

    for column in binary_columns:
        value = F.upper(F.trim(F.col(column)))

        prepared_df = prepared_df.withColumn(
            column,
            F.when(value == "Y", F.lit(1.0))
            .when(value == "N", F.lit(0.0))
            .otherwise(F.lit(None).cast("double")),
        )

    prepared_df = (
        prepared_df
        .withColumn(
            "policy_org_discount_per",
            F.expr(
                "try_cast(policy_org_discount_per AS DOUBLE)"
            ),
        )
        .withColumn(
            "policy_org_discount_per_missing",
            F.when(
                F.col("policy_org_discount_per").isNull(),
                F.lit(1.0),
            ).otherwise(F.lit(0.0)),
        )
    )

    return prepared_df

# COMMAND ----------

# Original business feature names, not one-hot encoded names
SELECTED_FEATURES =[
    "ieo_decile_2021",
    "web_cnt_12_month",
    "policy_family_type",
    "adult_age_min",
    "policy_premium_paid_cy_q3",
    "web_cnt_1_month",
    "policy_is_mbr_type_cvr_type",
    "housing_lending_rate",
    "web_cnt_3_month",
    "policy_annual_base_rate_amt",
    "policy_latest_coverchange_days_since",
    "call_cover_review_cnt_12_month",
    "policy_is_hosp_prod_excess_amt",
    "irsd_decile_2021",
    "policy_cover_type",
    "web_cnt_6_month",
    "without_contributor_adult_age_min",
    "female_adult_age_min",
    "policy_is_hosp_prod_rank",
    "policy_hospital_product_rank",
    "without_contributor_adult_age_max",
    "policy_premium_paid_cy_q2",
    "call_customer_service_cnt_12_month",
    "policy_blua_oda_claim_limit_cy",
    "policy_org_days_til_end",
    "policy_extras_product_rank",
    "TENURE_DAYS",
    "TENURE_MONTHS",
    "policy_family_type_code",
    "policy_lifestage_segment",
    "child_age_max",
    "policy_call_leg_count_other_12m",
    "policy_count_of_persons_covered",
    "policy_lifestage_sub_segment",
    "min_age",
    "policy_is_ancl_prod_rank",
    "Hosp_group_CorporateHospitalOffsale",
    "cash_rate_target",
    "child_age_min",
    "policy_is_hosp_prod_market_seg",
    "male_adult_age_min",
    "call_cover_review_cnt_1_month",
    "policy_latest_payment_method",
    "policy_org_discount_per",
    "call_cover_review_cnt_3_month",
    "policy_total_prev_hos_days_60_month",
    "policy_org_sub_type",
    "retail_visit_cnt_12_month",
    "female_adult_age_max",
    "policy_org_retention_offer",
    "mybupa_login_cnt_1_month",
    "person_location_state",
    "policy_is_hosp_prod_off_sale",
    "messaging_cnt_12_month",
    "policy_total_prev_hos_days_36_month",
    "policy_payment_arrangement",
    "adult_age_max",
    "policy_total_prev_hos_days_12_month",
    "policy_lifestage_segment_group",
    "policy_is_ancl_prod_off_sale",
    "policy_count_of_dependents",
    "avg_age",
    "blr_lifetime_tenure_days_avg",
    "policy_call_leg_talk_time_other_12m",
    "irsad_decile_2021",
    "Ancl_group_RetailAncillaryOffsale",
    "policy_latest_coverchange_6mths",
    "policy_is_hosp_prod_copay",
    "female_adult_cnt",
    "male_adult_age_max",
    "policy_is_ancl_prod_srv_sel",
    "policy_count_of_dependents_over_18",
    "call_retention_cnt_12_month",
    "policy_premium_paid_cy",
    "call_sales_cnt_12_month",
    "Ancl_group_RetailAncillaryOnsale",
    "ier_decile_2021",
    "policy_total_legs_12m",
    "policy_call_leg_hold_time_other_6m",
    "policy_anc_avg_outofpocket_per_claim_24_month",
    "min_lhc_person",
    "call_cover_review_cnt_9_month",
    "policy_status_cd",
    "retail_visit_cnt_1_month",
    "policy_count_of_dependents_0_to_5",
    "policy_hos_avg_days_per_claim_6_month",
    "policy_is_ddd_in_past_3_months",
    "blr_lifetime_tenure_days_max",
    "policy_premium_paid_py_q4",
    "policy_anc_avg_outofpocket_per_claim_12_month",
    "policy_total_prev_hos_days_24_month",
    "policy_total_talk_time_per_call_12m",
    "TENURE_YEARS",
    "policy_anc_outofpocket_to_spend_ratio_24_month",
    "policy_is_hosp_prod_tier",
    "policy_call_leg_talk_time_customer_service_1m",
    "policy_max_prev_hos_days_36_month",
    "months_to_end_of_fy",
    "Hosp_group_CorporateHospitalOnsale",
    "policy_fund_number",
    "retail_visit_cnt_3_month",
    "policy_premium_paid_py",
    "mybupa_login_cnt_9_month",
    "policy_min_prev_med_benefit_12_month",
    "policy_org_type",
    "policy_avg_prev_anc_outofpocket_12_month",
    "policy_avg_prev_hos_days_60_month",
    "days_to_max_lhc_person_expiry_date",
    "avg_lhc_person_age",
    "policy_call_leg_talk_time_sales_12m",
    "months_to_rate_rise",
    "call_cover_review_cnt_6_month",
    "policy_premium_paid_cy_q1",
    "policy_latest_coverchange_30days",
    "policy_total_prev_anc_outofpocket_6_month",
    "messaging_cnt_9_month",
    "policy_call_leg_hold_time_sales_6m",
    "policy_person_membership_details_relationship",
    "policy_call_leg_hold_time_other_3m",
    "policy_call_leg_talk_time_sales_1m",
    "blr_lifetime_tenure_days_sum",
    "call_sales_cnt_3_month",
    "policy_latest_coverchange_1yr",
    "policy_avg_prev_med_outofpocket_36_month",
    "policy_call_leg_hold_time_customer_service_1m",
    "Ancl_group_CorporateAncillaryOnsale",
    "policy_min_prev_anc_outofpocket_24_month",
    "policy_call_leg_talk_time_customer_service_3m",
    "policy_min_prev_med_benefit_24_month",
    "avg_lhc_person",
    "mybupa_login_cnt_12_month",
    "policy_anc_outofpocket_to_benefit_ratio_12_month",
    "call_sales_cnt_1_month",
    "policy_anc_outofpocket_to_benefit_ratio_24_month",
    "policy_is_ancl_prod_market_seg",
    "policy_call_leg_talk_time_other_3m",
    "policy_call_leg_talk_time_other_1m",
    "days_to_min_lhc_person_expiry_date",
    "policy_max_prev_hos_days_60_month",
    "policy_avg_prev_med_service_60_month",
    "policy_total_talk_time_per_call_1m",
    "policy_call_leg_hold_time_other_1m",
    "policy_call_leg_hold_time_retention_1m",
    "messaging_cnt_1_month",
    "policy_avg_prev_anc_outofpocket_24_month",
    "policy_max_prev_med_outofpocket_12_month",
    "blr_lifetime_tenure_days_min",
    "policy_is_scheduled_payment",
    "sales_channel_name",
    "messaging_cnt_3_month",
    "policy_med_avg_outofpocket_per_episode_36_month",
    "policy_max_prev_hos_days_12_month",
    "policy_call_leg_talk_time_sales_3m",
    "policy_med_outofpocket_to_benefit_ratio_12_month",
    "policy_med_outofpocket_to_spend_ratio_6_month",
    "policy_anc_outofpocket_to_spend_ratio_12_month",
    "policy_total_prev_anc_outofpocket_12_month",
    "policy_latest_call_last_leg",
    "policy_min_prev_hos_benefit_36_month",
    "policy_avg_prev_med_outofpocket_12_month",
    "policy_total_calls_12m",
    "mybupa_login_cnt_6_month",
    "policy_med_outofpocket_to_benefit_ratio_36_month",
    "policy_total_prev_med_episodes_12_month",
    "policy_is_ancl_prod_gap_free",
    "policy_total_prev_anc_outofpocket_24_month",
    "policy_min_prev_anc_service_24_month",
    "policy_total_prev_med_outofpocket_24_month",
    "policy_min_prev_hos_benefit_12_month",
    "policy_latest_coverchange_2yr",
    "policy_call_leg_talk_time_sales_6m",
    "policy_call_leg_talk_time_customer_service_12m",
    "policy_anc_outofpocket_to_spend_ratio_6_month",
    "policy_call_leg_talk_time_customer_service_6m",
    "policy_max_prev_anc_benefit_24_month",
    ]

# COMMAND ----------

assert len(SELECTED_FEATURES)==175 and len(set(SELECTED_FEATURES))==175
assert set(SELECTED_FEATURES).issubset(set(active_feature_columns)), '175 feature contract mismatch'
selected_categorical = [c for c in onehot_columns if c in SELECTED_FEATURES]
selected_numeric = [c for c in numeric_pipeline_columns if c in SELECTED_FEATURES]
assert set(selected_categorical+selected_numeric)==set(SELECTED_FEATURES)
for name,df in [('Train',train_full_df),('Validation',validation_full_df),('Test',test_full_df)]:
    missing = set(SELECTED_FEATURES)-set(df.columns)-{'policy_org_discount_per_missing'}
    assert not missing, f'{name}: missing features {sorted(missing)}'
preprocessor = ColumnTransformer(
    [('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=True),selected_categorical),
     ('numeric','passthrough',selected_numeric)],remainder='drop',sparse_threshold=0.3)
print(f'Feature contract: {len(SELECTED_FEATURES)} raw; {len(selected_categorical)} categorical; {len(selected_numeric)} numeric')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Training population and sampling evidence
# MAGIC
# MAGIC **Purpose.** Retain every positive training example and select the configured proportion of negative examples deterministically using policy ID and the fixed seed. Validation and Test are not downsampled.
# MAGIC
# MAGIC **Exit check.** Check positive retention and negative sample counts before collection.

# COMMAND ----------

train_positive_df=train_full_df.filter(F.col('target')==1)
train_negative_df=train_full_df.filter(F.col('target')==0)
positive_count=train_positive_df.count()
negative_count=train_negative_df.count()
negative_sample_count=int(round(negative_count*negative_sampling_rate))
train_negative_sampled_df=(train_negative_df
    .withColumn('_sampling_hash',F.xxhash64(F.col('policy_id'),F.lit(RANDOM_SEED)))
    .orderBy('_sampling_hash','policy_id').limit(negative_sample_count).drop('_sampling_hash'))
modelling_train_df=train_positive_df.unionByName(train_negative_sampled_df)
assert modelling_train_df.filter(F.col('target')==1).count()==positive_count
assert modelling_train_df.filter(F.col('target')==0).count()==negative_sample_count
modelling_validation_df=validation_full_df
modelling_test_df=test_full_df
sampling_evidence={'full_train_positives':positive_count,'full_train_negatives':negative_count,
                   'sampled_train_positives':positive_count,'sampled_train_negatives':negative_sample_count,
                   'negative_sampling_pct':NEGATIVE_SAMPLE_PCT}
print(sampling_evidence)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Driver collection and matrix preparation
# MAGIC
# MAGIC **Purpose.** Use one batch-based Spark-to-Pandas path for the selected features only. Convert numeric fields consistently, verify row counts and class presence, and report collection time and Pandas memory. **Operational risk:** collecting millions of rows on a Spot-VM driver can still be interrupted.
# MAGIC
# MAGIC **Exit check.** Train and Validation arrays and fitted preprocessing matrices must align in row count and feature order.

# COMMAND ----------

def add_batch_id(df: DataFrame, column: str, batch_count: int) -> DataFrame:
    """Assign deterministic hash-based collection batches by policy ID.
    
    Args:
        df: Input Spark DataFrame containing policy_id.
        column: Name of the temporary batch identifier.
        batch_count: Positive number of collection partitions.
    
    Returns:
        Spark DataFrame with the additional batch column.
    """
    assert batch_count > 0
    return df.withColumn(column,F.pmod(F.xxhash64(F.col('policy_id'),F.lit(RANDOM_SEED)),F.lit(batch_count)))

def prepare_pandas_batch(df: DataFrame):
    """Prepare one Spark batch and collect the selected 175 features to Pandas.
    
    Args:
        df: One Spark batch with target and required feature inputs.
    
    Returns:
        Tuple of feature DataFrame and int8 target array.
    """
    prepared=prepare_rfc_features(df).select(*SELECTED_FEATURES,'target')
    decimal_cols={f.name for f in prepared.schema.fields if isinstance(f.dataType,DecimalType)}
    if decimal_cols:
        prepared=prepared.select(*[F.col(c).cast('double').alias(c) if c in decimal_cols else F.col(c)
                                   for c in prepared.columns])
    pdf=prepared.toPandas()
    X=pdf[SELECTED_FEATURES].copy()
    for c in selected_numeric:
        X[c]=pd.to_numeric(X[c],errors='coerce').astype(np.float32)
    unexpected=set(X.select_dtypes(include=['object']).columns)-set(selected_categorical)
    assert not unexpected, f'Unexpected object columns: {unexpected}'
    return X,pdf['target'].to_numpy(dtype=np.int8)

def collect_split(df: DataFrame, batches: int, name: str):
    """Collect a complete modelling split in deterministic batches with integrity checks.
    
    Args:
        df: Spark split to collect.
        batches: Number of hash-based collection batches.
        name: Split name used in progress reporting.
    
    Returns:
        Tuple of feature DataFrame and target array.
    """
    start=time.perf_counter()
    batched=add_batch_id(df,'_collection_batch',batches)
    xs,ys=[],[]
    for i in range(batches):
        x,y=prepare_pandas_batch(batched.filter(F.col('_collection_batch')==i))
        xs.append(x);ys.append(y)
        print(f'{name} batch {i+1}/{batches}: {len(y):,} rows')
    X=pd.concat(xs,ignore_index=True)
    y=np.concatenate(ys)
    del xs,ys
    gc.collect()
    assert len(y)==df.count() and list(X.columns)==SELECTED_FEATURES
    assert set(np.unique(y))=={0,1}
    print(f'{name}: {X.shape}; {((time.perf_counter()-start)/60):.2f} min; '
          f'Pandas MB={X.memory_usage(deep=True).sum()/1048576:.1f}')
    return X,y
X_train,y_train=collect_split(modelling_train_df,collection_batches,'Train')
X_validation,y_validation=collect_split(modelling_validation_df,evaluation_batches,'Validation')
y_train_hpo=y_train
y_validation_hpo=y_validation
hpo_preprocessor=preprocessor
X_train_hpo=preprocessor.fit_transform(X_train)
X_validation_hpo=preprocessor.transform(X_validation)
if sparse.issparse(X_train_hpo): X_train_hpo=X_train_hpo.tocsr()
if sparse.issparse(X_validation_hpo): X_validation_hpo=X_validation_hpo.tocsr()
assert X_train_hpo.shape[1]==X_validation_hpo.shape[1]
print('Encoded features:',X_train_hpo.shape[1])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Evaluation and probability definitions
# MAGIC
# MAGIC **Purpose.** Centralize discrimination, ranking, threshold and probability-loss metrics. **Raw:** XGBoost output. **Stage 1:** adjustment for negative downsampling. **Stage 2:** not applied until calibration comparison and selection.
# MAGIC
# MAGIC **Exit check.** Validation evaluation must retain both classes; raw and corrected probabilities must be finite and in [0, 1].

# COMMAND ----------

RAW_THRESHOLD = 0.5

METRIC_ORDER = [
    "ROC-AUC",
    "PR-AUC",
    "Precision @ raw 0.5",
    "Recall @ raw 0.5",
    "F1 @ raw 0.5",
    "Lift @ Top 1%",
    "Lift @ Top 5%",
    "Lift @ Top 10%",
    "Lift @ Top 20%",
    "Stage 1 Corrected Brier",
    "Stage 1 Corrected Log Loss",
]

def correct_probabilities(    raw_scores: np.ndarray,    negative_sampling_rate: float,) -> np.ndarray:
    """Apply Stage 1 prior correction for uniformly downsampled negatives.
    
    Args:
        raw_scores: Uncalibrated XGBoost probabilities.
        negative_sampling_rate: Fraction of original negatives retained in Train.
    
    Returns:
        Prior-corrected probabilities; Stage 2 calibration is not applied.
    """
    raw_scores = np.asarray(raw_scores, dtype=np.float64)

    if not 0 < negative_sampling_rate <= 1:
        raise ValueError("negative_sampling_rate must be in (0, 1].")

    if not np.isfinite(raw_scores).all():
        raise ValueError("Probabilities must be finite.")

    if np.any((raw_scores < 0) | (raw_scores > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    return ( negative_sampling_rate * raw_scores  / ( 1.0 - raw_scores  + negative_sampling_rate * raw_scores)
    )

def calculate_lift(y_true: np.ndarray,scores: np.ndarray,pct: int,) -> float:   
    """Calculate lift in the highest-ranked percentage of scored records.
    
    Args:
        y_true: Binary observed outcomes.
        scores: Ranking scores for the same records.
        pct: Top population percentage.
    
    Returns:
        Positive rate in the top segment divided by overall prevalence.
    """
    prevalence = float(np.mean(y_true))

    if prevalence <= 0:
        raise ValueError("Lift requires positive observations.")

    top_count = max(1,int(np.ceil(len(y_true) * pct / 100)),)
    top_indices = np.argsort( -scores,kind="stable",)[:top_count]

    return float(np.mean(y_true[top_indices]) / prevalence)

def evaluate_scores(y_true: np.ndarray, raw_scores: np.ndarray, negative_sampling_rate: float,) -> dict[str, float]:
    """Evaluate ranking, threshold and Stage 1 probability-loss metrics.
    
    Args:
        y_true: Binary observed outcomes.
        raw_scores: Raw XGBoost probabilities.
        negative_sampling_rate: Training negative retention fraction.
    
    Returns:
        Named metrics including ROC-AUC, PR-AUC, lift and corrected losses.
    """
    y_true = np.asarray(y_true,dtype=np.int8,)
    raw_scores = np.asarray(raw_scores,dtype=np.float64,)

    assert set(np.unique(y_true)) == {0, 1}, ("Evaluation requires both target classes")

    if len(y_true) != len(raw_scores):
        raise ValueError("y_true and raw_scores must have the same length.")

    if not np.isfinite(raw_scores).all():
        raise ValueError("Probabilities must be finite.")

    if np.any((raw_scores < 0) | (raw_scores > 1)    ):
        raise ValueError("Probabilities must be between 0 and 1.")

    predictions = (raw_scores >= RAW_THRESHOLD).astype(np.int8)

    stage1_corrected_scores = correct_probabilities(raw_scores,negative_sampling_rate,)

    return {
        "ROC-AUC": roc_auc_score(y_true,raw_scores,),
        "PR-AUC": average_precision_score(y_true,raw_scores,),
        "Precision @ raw 0.5": precision_score(y_true,predictions,zero_division=0,),
        "Recall @ raw 0.5": recall_score(y_true,predictions,zero_division=0,),
        "F1 @ raw 0.5": f1_score(y_true,predictions,zero_division=0,),
        "Lift @ Top 1%": calculate_lift(y_true,raw_scores,1,),
        "Lift @ Top 5%": calculate_lift(y_true,raw_scores,5,),
        "Lift @ Top 10%": calculate_lift(y_true,raw_scores,10,),
        "Lift @ Top 20%": calculate_lift(y_true,raw_scores,20,),
        "Stage 1 Corrected Brier": brier_score_loss(y_true,stage1_corrected_scores,),
        "Stage 1 Corrected Log Loss": log_loss(y_true,stage1_corrected_scores,labels=[0, 1],),
    }

print("Baseline evaluation functions: PASS")

# COMMAND ----------

def metric_key(    split_name: str,    metric_name: str,) -> str:
    """Convert a display metric name into a stable MLflow metric key.
    """
    metric_names = {
        "ROC-AUC": "roc_auc",
        "PR-AUC": "pr_auc",
        "Precision @ raw 0.5": "precision_raw_0_5",
        "Recall @ raw 0.5": "recall_raw_0_5",
        "F1 @ raw 0.5": "f1_raw_0_5",
        "Lift @ Top 1%": "lift_top_01",
        "Lift @ Top 5%": "lift_top_05",
        "Lift @ Top 10%": "lift_top_10",
        "Lift @ Top 20%": "lift_top_20",
        "Stage 1 Corrected Brier": "stage1_corrected_brier",
        "Stage 1 Corrected Log Loss": "stage1_corrected_log_loss",
    }

    if metric_name not in metric_names:
        raise ValueError(f"Unsupported metric: {metric_name}")

    return (
        f"{split_name}_"
        f"{metric_names[metric_name]}"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. MLflow execution lineage
# MAGIC
# MAGIC **Purpose.** Start the parent MLflow run representing the complete RFC training execution. Subsequent Optuna trials are nested child runs; other stages contribute evidence to the parent.
# MAGIC
# MAGIC **Exit check.** Confirm the parent run ID is available for subsequent artifact and metric logging.

# COMMAND ----------

mlflow.set_experiment(mlflow_experiment)
mlflow.autolog(disable=True)
main_run=mlflow.start_run(run_name=f'rfc_full_{BATCH_PROCESS_ID}_175features')
main_run_id=main_run.info.run_id
mlflow.log_params({'batch_process_id':BATCH_PROCESS_ID,'random_seed':RANDOM_SEED,
                   'negative_sample_pct':NEGATIVE_SAMPLE_PCT,'selected_feature_count':len(SELECTED_FEATURES),
                   'encoded_feature_count':X_train_hpo.shape[1],'hpo_trial_count':hpo_trial_count,
                   'hpo_timeout_minutes':hpo_timeout_minutes,'hpo_early_stopping_rounds':hpo_early_stopping_rounds,
                   'hpo_n_jobs':hpo_n_jobs})
mlflow.log_dict(TABLES,'lineage/tables.json')
mlflow.log_dict(sampling_evidence,'lineage/sampling.json')
mlflow.log_dict({'selected_features':SELECTED_FEATURES,'categorical':selected_categorical,
                 'numeric':selected_numeric},'contract/features.json')
print('Main run:',main_run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Baseline benchmark
# MAGIC
# MAGIC **Purpose.** Train the baseline once on sampled Train, then evaluate on Validation. Retain the baseline as a comparison against HPO and record raw-versus-Stage-1 interpretation; Stage 2 is not yet fitted.
# MAGIC
# MAGIC **Exit check.** Capture Validation PR-AUC, runtime and baseline evidence without accessing Test.

# COMMAND ----------

baseline_start=time.perf_counter()
baseline_model=Pipeline([
    ('preprocessor',clone(preprocessor)),
    ('classifier',XGBClassifier(objective='binary:logistic',n_estimators=200,max_depth=4,
                                learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,
                                tree_method='hist',eval_metric='aucpr',random_state=RANDOM_SEED,n_jobs=16))])
baseline_model.fit(X_train,y_train)
baseline_raw=baseline_model.predict_proba(X_validation)[:,1]
baseline_metrics=evaluate_scores(y_validation,baseline_raw,negative_sampling_rate)
mlflow.log_metrics({metric_key('baseline_valid',k):float(v) for k,v in baseline_metrics.items()})
mlflow.log_metric('baseline_minutes',(time.perf_counter()-baseline_start)/60)
print('Baseline: raw XGBoost scores; Stage 1 corrected scores in corrected Brier/Log Loss; Stage 2 not applied')
print(baseline_metrics)
# Preserve total-gain importance evidence without retraining.
baseline_booster=baseline_model.named_steps['classifier'].get_booster()
mlflow.log_dict(baseline_booster.get_score(importance_type='total_gain'),
                'baseline/feature_importance_total_gain.json')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Hyperparameter optimization
# MAGIC
# MAGIC **Purpose.** Optuna proposes XGBoost hyperparameters; each trial is a nested MLflow run. Selection uses **Validation average precision (PR-AUC)** and records parameters, best iteration and elapsed time.
# MAGIC
# MAGIC **Exit check.** Select only completed trials. A lost Spot driver can interrupt an in-memory study.

# COMMAND ----------

def build_hpo_classifier(        trial: optuna.Trial,    ) -> XGBClassifier:
    """Build an XGBoost classifier from Optuna-suggested hyperparameters.
    
    Args:
        trial: Active Optuna trial.
    
    Returns:
        Configured but unfitted XGBClassifier.
    """
    return XGBClassifier(
        objective="binary:logistic",
        n_estimators=trial.suggest_int("n_estimators",300,800,step=100,),
        max_depth=trial.suggest_int("max_depth",3,6,),
        learning_rate=trial.suggest_float("learning_rate",0.03,0.12,log=True,),
        min_child_weight=trial.suggest_float("min_child_weight",1.0,10.0,log=True,),
        subsample=trial.suggest_float("subsample",0.7,1.0,),
        colsample_bytree=trial.suggest_float("colsample_bytree",0.6,1.0,),
        gamma=trial.suggest_float("gamma",0.0,3.0,),
        reg_alpha=trial.suggest_float("reg_alpha",1e-4,3.0,log=True,),
        reg_lambda=trial.suggest_float("reg_lambda",0.1,10.0,log=True,),
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=(hpo_early_stopping_rounds),
        random_state=RANDOM_SEED,
        n_jobs=hpo_n_jobs,
    )

def hpo_objective(trial: optuna.Trial,) -> float:
    """Fit one HPO candidate and log a nested MLflow trial run.
    
    Args:
        trial: Active Optuna trial.
    
    Returns:
        Validation PR-AUC used for trial ranking.
    """
    trial_start = time.perf_counter()

    classifier = build_hpo_classifier(trial)

    with mlflow.start_run(run_name=f"trial_{trial.number:03d}",nested=True,):
        fit_start = time.perf_counter()

        classifier.fit(X_train_hpo,y_train_hpo,eval_set=[(X_validation_hpo,y_validation_hpo,)],verbose=False,)

        fit_minutes = (time.perf_counter() - fit_start) / 60

        score_start = time.perf_counter()

        validation_scores = (classifier.predict_proba(X_validation_hpo)[:, 1]            )

        trial_validation_metrics = (evaluate_scores(y_validation_hpo,validation_scores,negative_sampling_rate,))

        score_minutes = (time.perf_counter() - score_start) / 60

        trial_minutes = (time.perf_counter() - trial_start) / 60

        best_iteration = (
            int(classifier.best_iteration)
            if classifier.best_iteration is not None
            else int(
                classifier.n_estimators - 1
            )
        )

        mlflow.log_params({
            **trial.params,
            "algorithm": "xgboost",
            
            "negative_sample_pct": NEGATIVE_SAMPLE_PCT,
            "positive_sample_pct": 100,
            "objective_metric": "validation_pr_auc",
            "early_stopping_rounds": hpo_early_stopping_rounds,
            "random_seed": RANDOM_SEED,
            "selected_feature_count": len(SELECTED_FEATURES),
            "encoded_feature_count": X_train_hpo.shape[1],
        })

        mlflow.log_metrics({
            **{
                metric_key(
                    "valid",
                    metric_name,
                ): float(metric_value)
                for metric_name, metric_value
                in trial_validation_metrics.items()
            },
            "trial_minutes": trial_minutes,
            "fit_minutes": fit_minutes,
            "score_minutes": score_minutes,
            "best_iteration":
                float(best_iteration),
        })

        trial.set_user_attr("best_iteration",best_iteration,)
        trial.set_user_attr("trial_minutes",trial_minutes,)
        trial.set_user_attr("validation_lift_top_05",float(trial_validation_metrics["Lift @ Top 5%"]),)
        trial.set_user_attr("validation_stage1_corrected_brier",float(trial_validation_metrics["Stage 1 Corrected Brier"]),)

        objective_value = float(trial_validation_metrics["PR-AUC"])

    del classifier, validation_scores
    gc.collect()

    return objective_value

print("HPO objective configuration: PASS")

# COMMAND ----------

if not run_hpo:
    raise ValueError('Current end-to-end contract requires HPO; run_hpo must be True')
hpo_study=optuna.create_study(study_name=f'rfc_xgb_hpo_{BATCH_PROCESS_ID}',direction='maximize',
                              sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
hpo_study.optimize(hpo_objective,n_trials=hpo_trial_count,
                   timeout=hpo_timeout_minutes*60 if hpo_timeout_minutes else None,
                   gc_after_trial=True,show_progress_bar=True)
completed=[t for t in hpo_study.trials if t.state==optuna.trial.TrialState.COMPLETE]
assert completed, 'No successful HPO trial'
mlflow.log_metrics({'hpo_completed_trials':len(completed),'hpo_best_validation_pr_auc':float(hpo_study.best_value)})
mlflow.log_dict({'best_params':hpo_study.best_params,'best_trial':hpo_study.best_trial.number,
                 'best_iteration':hpo_study.best_trial.user_attrs['best_iteration']},'hpo/winner.json')
print('Best HPO trial:',hpo_study.best_trial.number,hpo_study.best_value)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Freeze model selection
# MAGIC
# MAGIC **Purpose.** Use the winning trial configuration and best-iteration evidence to refit one selected model. Freeze its preprocessor, parameters and 175-feature input contract before final Test evaluation.
# MAGIC
# MAGIC **Exit check.** No Test-derived changes to the selected model are permitted.

# COMMAND ----------

best_trial=hpo_study.best_trial
selected_n_estimators=int(best_trial.user_attrs['best_iteration'])+1
best_hpo_params={**hpo_study.best_params,'n_estimators':selected_n_estimators}
selected_model=XGBClassifier(objective='binary:logistic',**best_hpo_params,tree_method='hist',
                             eval_metric='aucpr',random_state=RANDOM_SEED,n_jobs=hpo_n_jobs)
refit_start=time.perf_counter()
selected_model.fit(X_train_hpo,y_train,verbose=False)
mlflow.log_metric('final_refit_minutes',(time.perf_counter()-refit_start)/60)
selected_validation_raw=selected_model.predict_proba(X_validation_hpo)[:,1]
selected_validation_metrics=evaluate_scores(y_validation,selected_validation_raw,negative_sampling_rate)
mlflow.log_metrics({metric_key('winner_valid',k):float(v) for k,v in selected_validation_metrics.items()})
mlflow.log_dict({'parameters':best_hpo_params,'selected_features':SELECTED_FEATURES,
                 'encoded_features':X_train_hpo.shape[1]},'final/frozen_model.json')
print('Winner refit:',selected_n_estimators,'trees; Validation PR-AUC',selected_validation_metrics['PR-AUC'])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Explainability evidence
# MAGIC
# MAGIC **Purpose.** Produce XGBoost total-gain importance and SHAP outputs from the selected model. Artifacts support model governance and business interpretation; they do not establish causality.
# MAGIC
# MAGIC **Exit check.** Confirm logged plots and data correspond to the frozen selected model.

# COMMAND ----------

gain=selected_model.get_booster().get_score(importance_type='total_gain')
encoded_names=preprocessor.get_feature_names_out()
gain_named={str(encoded_names[int(k[1:])]):float(v) for k,v in gain.items()}
mlflow.log_dict(gain_named,'explainability/total_gain.json')
# SHAP uses 2,000 Validation rows, matching the previously tested RFC approach.
# Explanations are for the frozen selected XGBoost model, before calibration.
shap_sample_rows = min(2000, X_validation_hpo.shape[0])
shap_input = X_validation_hpo[:shap_sample_rows]
explainer = shap.TreeExplainer(selected_model)
shap_values = explainer.shap_values(shap_input)
encoded_feature_names = preprocessor.get_feature_names_out()
assert shap_values.shape[1] == len(encoded_feature_names)
shap_importance = pd.DataFrame({
    'encoded_feature': encoded_feature_names,
    'mean_abs_shap': np.abs(shap_values).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=False)
mlflow.log_table(shap_importance, artifact_file='explainability/shap_importance.json')
plt.figure(figsize=(11,7))
shap.summary_plot(shap_values, shap_input, feature_names=encoded_feature_names,
                  show=False, max_display=25, plot_type='bar')
plt.tight_layout()
shap_plot_path='/tmp/rfc_shap_summary_bar.png'
plt.savefig(shap_plot_path,dpi=130,bbox_inches='tight')
mlflow.log_artifact(shap_plot_path,artifact_path='explainability')
plt.close('all')
print('SHAP Validation sample:',shap_sample_rows)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Calibration population
# MAGIC
# MAGIC **Purpose.** Preserve the existing Validation-assigned policy/snapshot population definition for Stage 2 calibration. This is distinct from the persisted unique-policy Validation split and must be reviewed as an explicit modelling assumption.
# MAGIC
# MAGIC **Exit check.** Do not silently redefine the calibration population.

# COMMAND ----------

# Build policy-snapshot populations for Stage 2 calibration

stage2_manifest_df = (
    manifest_df
    .select(
        "policy_id",
        "dataset",
    )
)

stage2_source_df = (
    source_df
    .join(
        F.broadcast(stage2_manifest_df),
        "policy_id",
        "inner",
    )
)

stage2_validation_df = (
    stage2_source_df
    .filter(F.col("dataset") == "validation")
    .drop("dataset")
)

# Only Validation is accessed for Stage 2 model selection.
print('Stage 2 calibration source: Validation-policy snapshots only')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Calibration scoring preparation
# MAGIC
# MAGIC **Purpose.** Score the existing calibration population in controlled batches and retain policy identifiers for grouped validation. Stage 1 probabilities become the inputs to Stage 2 candidates.
# MAGIC
# MAGIC **Exit check.** Check prediction counts, policy grouping and finite probabilities.

# COMMAND ----------

# COMMAND ----------
# Score Stage 2 Validation policy-snapshot population

stage2_validation_batched_df = add_batch_id(
    stage2_validation_df,
    "_stage2_batch",
    stage2_scoring_batches,
)

stage2_validation_parts = []

for batch_id in range(stage2_scoring_batches):
    batch_df = stage2_validation_batched_df.filter(
        F.col("_stage2_batch") == batch_id
    )

    # Keys and features must come from the same Spark-to-Pandas collection.
    # Independent .toPandas() actions do not guarantee matching row order.
    prepared_batch = prepare_rfc_features(batch_df).select(
        'policy_id', 'effective_dttm', *SELECTED_FEATURES, 'target'
    )
    decimal_cols = {f.name for f in prepared_batch.schema.fields
                    if isinstance(f.dataType, DecimalType)}
    if decimal_cols:
        prepared_batch = prepared_batch.select(*[
            F.col(c).cast('double').alias(c) if c in decimal_cols else F.col(c)
            for c in prepared_batch.columns
        ])
    batch_pdf = prepared_batch.toPandas()
    batch_keys_pdf = batch_pdf[['policy_id','effective_dttm']].copy()
    X_part = batch_pdf[SELECTED_FEATURES].copy()
    for c in selected_numeric:
        X_part[c] = pd.to_numeric(X_part[c], errors='coerce').astype(np.float32)
    y_part = batch_pdf['target'].to_numpy(dtype=np.int8)

    X_part_hpo = hpo_preprocessor.transform(
        X_part
    )

    if sparse.issparse(X_part_hpo):
        X_part_hpo = X_part_hpo.tocsr()

    raw_scores_part = selected_model.predict_proba(
        X_part_hpo
    )[:, 1]

    stage1_scores_part = correct_probabilities(
        raw_scores_part,
        negative_sampling_rate,
    )

    batch_result_pdf = batch_keys_pdf.copy()
    batch_result_pdf["target"] = y_part
    batch_result_pdf["raw_score"] = (
        raw_scores_part.astype(np.float32)
    )
    batch_result_pdf["stage1_score"] = (
        stage1_scores_part.astype(np.float32)
    )

    stage2_validation_parts.append(
        batch_result_pdf
    )

    print(
        f"Stage 2 Validation batch "
        f"{batch_id + 1}/{stage2_scoring_batches}: "
        f"{len(y_part):,} rows"
    )

    del (
        batch_keys_pdf,
        X_part,
        y_part,
        X_part_hpo,
        raw_scores_part,
        stage1_scores_part,
        batch_result_pdf,
    )

    gc.collect()

stage2_validation_scores_pd = pd.concat(
    stage2_validation_parts,
    ignore_index=True,
)

del stage2_validation_parts
gc.collect()

assert len(stage2_validation_scores_pd) == (
    stage2_validation_df.count()
)

assert stage2_validation_scores_pd['policy_id'].nunique() == stage2_validation_df.select('policy_id').distinct().count()

assert set(
    stage2_validation_scores_pd[
        "target"
    ].unique()
) == {0, 1}

assert (
    stage2_validation_scores_pd[
        ["raw_score", "stage1_score"]
    ]
    .notna()
    .all()
    .all()
)

assert (
    stage2_validation_scores_pd[
        ["raw_score", "stage1_score"]
    ]
    .apply(
        lambda column: column.between(
            0.0,
            1.0,
        ).all()
    )
    .all()
)

print(
    f"Stage 2 Validation rows: "
    f"{len(stage2_validation_scores_pd):,}"
)

print(
    f"Stage 2 Validation policies: "
    f"{stage2_validation_scores_pd['policy_id'].nunique():,}"
)

print(
    f"Observed prevalence: "
    f"{stage2_validation_scores_pd['target'].mean():.4%}"
)

print(
    f"Mean raw score: "
    f"{stage2_validation_scores_pd['raw_score'].mean():.4%}"
)

print(
    f"Mean Stage 1 score: "
    f"{stage2_validation_scores_pd['stage1_score'].mean():.4%}"
)

print("Stage 2 Validation scoring: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Calibration candidate comparison
# MAGIC
# MAGIC **Purpose.** Evaluate Platt scaling and Isotonic regression using the notebook’s grouped Validation cross-validation procedure. Compare recorded evidence rather than presupposing a winning method.
# MAGIC
# MAGIC **Exit check.** Keep calibration selection independent of the untouched Test split.

# COMMAND ----------

# COMMAND ----------
# Compare Stage 2 calibration methods using policy-grouped CV

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, log_loss

stage2_y = (
    stage2_validation_scores_pd["target"]
    .to_numpy(dtype=np.int8)
)

stage2_stage1_scores = (
    stage2_validation_scores_pd["stage1_score"]
    .to_numpy(dtype=np.float64)
)

stage2_policy_ids = (
    stage2_validation_scores_pd["policy_id"]
    .to_numpy()
)

group_kfold = GroupKFold(
    n_splits=stage2_cv_folds
)

platt_oof_scores = np.zeros(
    len(stage2_y),
    dtype=np.float64,
)

isotonic_oof_scores = np.zeros(
    len(stage2_y),
    dtype=np.float64,
)

for fold, (fit_idx, valid_idx) in enumerate(
    group_kfold.split(
        stage2_stage1_scores,
        stage2_y,
        groups=stage2_policy_ids,
    ),
    start=1,
):
    platt_model = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
    )

    platt_model.fit(
        stage2_stage1_scores[
            fit_idx
        ].reshape(-1, 1),
        stage2_y[fit_idx],
    )

    platt_oof_scores[valid_idx] = (
        platt_model.predict_proba(
            stage2_stage1_scores[
                valid_idx
            ].reshape(-1, 1)
        )[:, 1]
    )

    isotonic_model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )

    isotonic_model.fit(
        stage2_stage1_scores[fit_idx],
        stage2_y[fit_idx],
    )

    isotonic_oof_scores[valid_idx] = (
        isotonic_model.predict(
            stage2_stage1_scores[
                valid_idx
            ]
        )
    )

    print(
        f"Stage 2 calibration fold "
        f"{fold}/{stage2_cv_folds}: PASS"
    )

stage1_brier = brier_score_loss(
    stage2_y,
    stage2_stage1_scores,
)

stage1_logloss = log_loss(
    stage2_y,
    stage2_stage1_scores,
    labels=[0, 1],
)

platt_brier = brier_score_loss(
    stage2_y,
    platt_oof_scores,
)

platt_logloss = log_loss(
    stage2_y,
    platt_oof_scores,
    labels=[0, 1],
)

isotonic_brier = brier_score_loss(
    stage2_y,
    isotonic_oof_scores,
)

isotonic_logloss = log_loss(
    stage2_y,
    isotonic_oof_scores,
    labels=[0, 1],
)

print("\nStage 2 Validation calibration comparison")
print(
    f"Observed prevalence: "
    f"{stage2_y.mean():.6f}"
)
print(
    f"Mean Stage 1 score: "
    f"{stage2_stage1_scores.mean():.6f}"
)
print(
    f"Mean Platt score: "
    f"{platt_oof_scores.mean():.6f}"
)
print(
    f"Mean Isotonic score: "
    f"{isotonic_oof_scores.mean():.6f}"
)

print("\nStage 1")
print(f"Brier: {stage1_brier:.6f}")
print(f"Log Loss: {stage1_logloss:.6f}")

print("\nPlatt")
print(f"Brier: {platt_brier:.6f}")
print(f"Log Loss: {platt_logloss:.6f}")

print("\nIsotonic")
print(f"Brier: {isotonic_brier:.6f}")
print(f"Log Loss: {isotonic_logloss:.6f}")

print("\nStage 2 calibration comparison: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 16. Calibration decision and freeze
# MAGIC
# MAGIC **Purpose.** Select the Stage 2 candidate from the recorded Validation evidence and freeze the chosen calibrator. The production probability flow is **features → preprocessing → XGBoost raw → Stage 1 → selected Stage 2**.
# MAGIC
# MAGIC **Exit check.** No calibration method changes after Test results are viewed.

# COMMAND ----------

calibration_comparison=pd.DataFrame([
    {'method':'platt','brier':platt_brier,'log_loss':platt_logloss},
    {'method':'isotonic','brier':isotonic_brier,'log_loss':isotonic_logloss},
]).sort_values(['brier','log_loss'],kind='stable').reset_index(drop=True)
selected_calibration_method=str(calibration_comparison.iloc[0]['method'])
mlflow.log_table(calibration_comparison,artifact_file='calibration/validation_cv_comparison.json')
mlflow.log_param('stage2_selected_method',selected_calibration_method)
if selected_calibration_method=='platt':
    final_stage2_calibrator=LogisticRegression(solver='lbfgs',max_iter=1000)
    final_stage2_calibrator.fit(stage2_stage1_scores.reshape(-1,1),stage2_y)
else:
    final_stage2_calibrator=IsotonicRegression(y_min=0.0,y_max=1.0,out_of_bounds='clip')
    final_stage2_calibrator.fit(stage2_stage1_scores,stage2_y)
def apply_stage2(scores):
    """Apply the selected Stage 2 calibrator to Stage 1 probabilities.
    """
    scores=np.asarray(scores,dtype=np.float64)
    if selected_calibration_method=='platt':
        return final_stage2_calibrator.predict_proba(scores.reshape(-1,1))[:,1]
    return final_stage2_calibrator.predict(scores)
print(calibration_comparison)
print('Selected Stage 2:',selected_calibration_method)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 17. Untouched Test assessment
# MAGIC
# MAGIC **Purpose.** Only now collect and score the held-out Test population. Report raw, Stage 1 and final Stage 2 probability performance using the frozen model and calibrator.
# MAGIC
# MAGIC **Exit check.** Test is an evaluation-only gate, not a tuning dataset.

# COMMAND ----------

X_test,y_test=collect_split(modelling_test_df,evaluation_batches,'Test')
X_test_encoded=preprocessor.transform(X_test)
if sparse.issparse(X_test_encoded): X_test_encoded=X_test_encoded.tocsr()
test_raw=selected_model.predict_proba(X_test_encoded)[:,1]
test_stage1=correct_probabilities(test_raw,negative_sampling_rate)
test_stage2=apply_stage2(test_stage1)
test_raw_metrics=evaluate_scores(y_test,test_raw,negative_sampling_rate)
mlflow.log_metrics({metric_key('test',k):float(v) for k,v in test_raw_metrics.items()})
mlflow.log_metrics({'test_raw_brier':brier_score_loss(y_test,test_raw),
                    'test_raw_log_loss':log_loss(y_test,test_raw,labels=[0,1]),
                    'test_stage1_brier':brier_score_loss(y_test,test_stage1),
                    'test_stage1_log_loss':log_loss(y_test,test_stage1,labels=[0,1]),
                    'test_stage2_brier':brier_score_loss(y_test,test_stage2),
                    'test_stage2_log_loss':log_loss(y_test,test_stage2,labels=[0,1]),
                    'test_stage2_mean_probability':float(np.mean(test_stage2))})
print('Final Test PR-AUC:',test_raw_metrics['PR-AUC'])
print('Test Brier raw / Stage1 / Stage2:',brier_score_loss(y_test,test_raw),
      brier_score_loss(y_test,test_stage1),brier_score_loss(y_test,test_stage2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 18. Deployable model contract
# MAGIC
# MAGIC **Purpose.** Package the complete inference path as an MLflow PyFunc model with signature and example. Compare manual predictions with the wrapper and a reloaded MLflow model to detect serialization or preprocessing drift.
# MAGIC
# MAGIC **Exit check.** Require numerical equivalence before accepting the model URI.

# COMMAND ----------

class RFCModelWrapper(mlflow.pyfunc.PythonModel):

    """MLflow PyFunc wrapper for the frozen RFC end-to-end probability pipeline.
    """
    def __init__(
        self,
        preprocessor,
        classifier,
        stage2_calibrator,
        selected_features,
        negative_sampling_rate,
        stage2_method,
    ):
        """Store the fitted preprocessing, classifier and calibration components.
        """
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.stage2_calibrator = stage2_calibrator
        self.selected_features = list(selected_features)
        self.negative_sampling_rate = float(negative_sampling_rate)
        self.stage2_method = stage2_method

    def predict(
        self,
        context,
        model_input,
        params=None,
    ):
        """Return final calibrated RFC probabilities for a feature DataFrame.
        """
        missing_features = sorted(
            set(self.selected_features)
            - set(model_input.columns)
        )

        if missing_features:
            raise ValueError(
                f"Missing required RFC features: "
                f"{missing_features}"
            )

        X = model_input[
            self.selected_features
        ].copy()

        X_transformed = (
            self.preprocessor.transform(X)
        )

        raw_scores = (
            self.classifier.predict_proba(
                X_transformed
            )[:, 1]
        )

        stage1_scores = (
            self.negative_sampling_rate
            * raw_scores
            / (
                1.0
                - raw_scores
                + self.negative_sampling_rate
                * raw_scores
            )
        )

        final_scores = (
            (self.stage2_calibrator.predict_proba(stage1_scores.reshape(-1,1))[:,1]
             if self.stage2_method == 'platt' else self.stage2_calibrator.predict(stage1_scores))
        )

        return pd.DataFrame({
            "probability": np.asarray(
                final_scores,
                dtype=np.float64,
            )
        })

# COMMAND ----------

rfc_pyfunc_model=RFCModelWrapper(preprocessor,selected_model,final_stage2_calibrator,
                                SELECTED_FEATURES,negative_sampling_rate,selected_calibration_method)
input_example=X_validation[SELECTED_FEATURES].head(5).copy()
manual_prediction=apply_stage2(correct_probabilities(
    selected_model.predict_proba(preprocessor.transform(input_example))[:,1],negative_sampling_rate))
local_prediction=rfc_pyfunc_model.predict(None,input_example)['probability'].to_numpy()
assert np.allclose(local_prediction,manual_prediction,rtol=1e-10,atol=1e-12)
model_signature=infer_signature(input_example,pd.DataFrame({'probability':local_prediction}))
mlflow.log_dict({'selected_features':SELECTED_FEATURES,'stage1_negative_sampling_rate':negative_sampling_rate,
                 'stage2_method':selected_calibration_method,'hpo_best_trial':best_trial.number},
                'final/scoring_contract.json')
model_info=mlflow.pyfunc.log_model(name='rfc_end_to_end_model',python_model=rfc_pyfunc_model,
                                  input_example=input_example,signature=model_signature)
loaded=mlflow.pyfunc.load_model(model_info.model_uri)
reloaded=loaded.predict(input_example)['probability'].to_numpy()
assert np.allclose(reloaded,manual_prediction,rtol=1e-10,atol=1e-12)
print('Reload equivalence: PASS',model_info.model_uri)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 19. Run closure and handover
# MAGIC
# MAGIC **Purpose.** Summarize the baseline, HPO winner, explanation artifacts, calibration decision, untouched Test performance and final model URI. Close the main MLflow run after logging.
# MAGIC
# MAGIC **Exit check.** Record the final run ID and model URI for governance and downstream review.

# COMMAND ----------

print('Main MLflow run:',main_run_id)
print('Baseline Validation PR-AUC:',baseline_metrics['PR-AUC'])
print('HPO winner Validation PR-AUC:',hpo_study.best_value)
print('Selected refit Validation PR-AUC:',selected_validation_metrics['PR-AUC'])
print('Calibration selection:',selected_calibration_method)
print('Final Test PR-AUC:',test_raw_metrics['PR-AUC'])
print('Final model URI:',model_info.model_uri)
print('SHAP: logged 2,000-row (or smaller) Validation summary')
mlflow.end_run()
print('RFC main run: COMPLETE')
