# Databricks notebook source
# MAGIC %pip install bupaml==2.1.6.dev2 

# COMMAND ----------

# %pip install mlflow-skinny==3.18.0

# COMMAND ----------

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

dbutils.widgets.removeAll()

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import importlib.metadata as md

for p in [
    "numpy", "bupaml", "xgboost", "scikit-learn",
    "category_encoders", "optuna", "shap", "mlflow-skinny"
]:
    print(f"{p:20} {md.version(p)}")

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow

print("MLflow import OK")
print("Version:", mlflow.__version__)

# COMMAND ----------

import gc
import math
import time
from importlib.metadata import version

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, NumericType, StringType, TimestampType
from pyspark.sql.window import Window
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from BupaML import BupaModel
from BupaML.ml.BupaModel import BupaModel
from BupaML.ml.utils import register_model_by_run_id, update_model_metadata
from BupaML.ml.metrics import log_metrics
from BupaML.utils import generate_batch_process_dttm
from BupaML.loganalytics import framework_logger

spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

from datetime import datetime, timedelta
from functools import reduce
from BupaML.ml.utils import generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, to_timestamp

# COMMAND ----------

client = FeatureEngineeringClient()

# COMMAND ----------

import importlib.metadata

packages = [
    "numpy",
    "bupaml",
    "xgboost",
    "scikit-learn",
    "category_encoders",
    "optuna",
    "shap",
    "mlflow-skinny",
]

for package in packages:
    try:
        print(f"{package}: {importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

# DBTITLE 1,Configuration

# RFC | XGBoost Training
#  Uses the persisted RFC unique-policy Train / Validation / Test datasets.
#  Validation is used for model selection. Test remains holdout until final evaluation.

from pyspark.sql import functions as F

BATCH_PROCESS_ID = "20261119034822"
RANDOM_SEED = 42

source_table = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_3_NS"
)

manifest_table = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_unique_policy_manifest"
)

train_table = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_train_unique_policy"
)

validation_table = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_validation_unique_policy"
)

test_table = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_unique_policy"
)

tables = {
    "Source": source_table,
    "Manifest": manifest_table,
    "Train": train_table,
    "Validation": validation_table,
    "Test": test_table,
}

for table_name, table_path in tables.items():
    assert spark.catalog.tableExists(table_path), (
        f"Missing persisted Delta table: {table_path}"
    )
    print(f"{table_name}: {table_path}")

source_df = spark.table(source_table)
manifest_df = spark.table(manifest_table)
train_full_df = spark.table(train_table)
validation_full_df = spark.table(validation_table)
test_full_df = spark.table(test_table)

print("RFC persisted datasets loaded successfully")

# COMMAND ----------

# DBTITLE 1,HPO donfigurations
run_hpo = True

# COMMAND ----------

# COMMAND ----------
# Validate persisted Train / Validation / Test datasets

persisted_datasets = {
    "Train": train_full_df,
    "Validation": validation_full_df,
    "Test": test_full_df,
}

summary_rows = []

for name, df in persisted_datasets.items():
    stats = (
        df.agg(
            F.count("*").alias("rows"),
            F.countDistinct("policy_id").alias("policies"),
            F.sum("target").alias("positives"),
        )
        .withColumn("negatives", F.col("rows") - F.col("positives"))
        .withColumn("target_rate", F.col("positives") / F.col("rows"))
        .first()
    )

    summary_rows.append((
        name,
        stats["rows"],
        stats["policies"],
        stats["positives"],
        stats["negatives"],
        float(stats["target_rate"]),
    ))

summary_df = spark.createDataFrame(
    summary_rows,
    ["dataset", "rows", "policies", "positives", "negatives", "target_rate"]
)

display(
    summary_df.withColumn(
        "target_rate_pct",
        F.round(F.col("target_rate") * 100, 4)
    )
)

for name, df in persisted_datasets.items():
    duplicate_policies = (
        df.groupBy("policy_id")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )
    print(f"{name} duplicate policies: {duplicate_policies:,}")

train_validation_overlap = (
    train_full_df.select("policy_id")
    .join(validation_full_df.select("policy_id"), "policy_id", "inner")
    .count()
)

train_test_overlap = (
    train_full_df.select("policy_id")
    .join(test_full_df.select("policy_id"), "policy_id", "inner")
    .count()
)

validation_test_overlap = (
    validation_full_df.select("policy_id")
    .join(test_full_df.select("policy_id"), "policy_id", "inner")
    .count()
)

print(f"Train / Validation policy overlap: {train_validation_overlap:,}")
print(f"Train / Test policy overlap: {train_test_overlap:,}")
print(f"Validation / Test policy overlap: {validation_test_overlap:,}")

assert train_validation_overlap == 0
assert train_test_overlap == 0
assert validation_test_overlap == 0

print("Persisted split integrity checks passed")

# COMMAND ----------

assert train_validation_overlap == 0
assert train_test_overlap == 0
assert validation_test_overlap == 0

print("Persisted split integrity checks passed")

# COMMAND ----------

display(manifest_df.limit(10))
print(manifest_df.columns)

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 3: Manifest reconciliation

# COMMAND ----------

# COMMAND ----------
# Reconcile persisted datasets against unique-policy manifest

manifest_summary_df = (
    manifest_df
    .groupBy("dataset")
    .agg(
        F.count("*").alias("manifest_rows"),
        F.countDistinct("policy_id").alias("manifest_policies"),
        F.sum("policy_target").alias("manifest_positives"),
    )
    .withColumn(
        "manifest_negatives",
        F.col("manifest_rows") - F.col("manifest_positives")
    )
    .withColumn(
        "manifest_target_rate",
        F.col("manifest_positives") / F.col("manifest_rows")
    )
    .orderBy("dataset")
)

display(
    manifest_summary_df.withColumn(
        "manifest_target_rate_pct",
        F.round(F.col("manifest_target_rate") * 100, 4)
    )
)

manifest_duplicates = (
    manifest_df
    .groupBy("policy_id")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

print(f"Manifest duplicate policies: {manifest_duplicates:,}")

for dataset_name, dataset_df in {
    "train": train_full_df,
    "validation": validation_full_df,
    "test": test_full_df,
}.items():

    manifest_split_df = (
        manifest_df
        .filter(F.col("dataset") == dataset_name)
        .select(
            "policy_id",
            "selected_effective_dttm",
            "policy_target"
        )
    )

    missing_from_persisted = (
        manifest_split_df
        .select("policy_id")
        .join(
            dataset_df.select("policy_id"),
            "policy_id",
            "left_anti"
        )
        .count()
    )

    missing_from_manifest = (
        dataset_df
        .select("policy_id")
        .join(
            manifest_split_df.select("policy_id"),
            "policy_id",
            "left_anti"
        )
        .count()
    )

    snapshot_mismatch = (
        dataset_df
        .select("policy_id", "effective_dttm")
        .join(manifest_split_df, "policy_id")
        .filter(
            F.col("effective_dttm") !=
            F.col("selected_effective_dttm")
        )
        .count()
    )

    target_mismatch = (
        dataset_df
        .select("policy_id", "target")
        .join(manifest_split_df, "policy_id")
        .filter(
            F.col("target") != F.col("policy_target")
        )
        .count()
    )

    print(f"\n{dataset_name.upper()}")
    print(f"Missing from persisted table: {missing_from_persisted:,}")
    print(f"Missing from manifest: {missing_from_manifest:,}")
    print(f"Selected snapshot mismatches: {snapshot_mismatch:,}")
    print(f"Target mismatches: {target_mismatch:,}")

    assert missing_from_persisted == 0
    assert missing_from_manifest == 0
    assert snapshot_mismatch == 0
    assert target_mismatch == 0

assert manifest_duplicates == 0

print("\nManifest reconciliation checks passed")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 4: snapshot representation

# COMMAND ----------

# COMMAND ----------
# Validate selected snapshot representation

snapshot_summary_df = (
    manifest_df
    .groupBy("selected_effective_dttm")
    .agg(
        F.count("*").alias("policies"),
        F.sum("policy_target").alias("positives"),
    )
    .withColumn(
        "negatives",
        F.col("policies") - F.col("positives")
    )
    .withColumn(
        "target_rate_pct",
        F.round(
            F.col("positives") / F.col("policies") * 100,
            4
        )
    )
    .orderBy("selected_effective_dttm")
)

display(snapshot_summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 5: understand exactly where this uplift came from

# COMMAND ----------

# COMMAND ----------
# Profile unique-policy selection by target and eligible snapshot count

eligible_snapshot_summary_df = (
    manifest_df
    .groupBy(
        "policy_target",
        "eligible_snapshot_count"
    )
    .agg(
        F.count("*").alias("policies")
    )
    .orderBy(
        "policy_target",
        "eligible_snapshot_count"
    )
)

display(eligible_snapshot_summary_df)

target_eligibility_summary_df = (
    manifest_df
    .groupBy("policy_target")
    .agg(
        F.count("*").alias("policies"),
        F.round(
            F.avg("eligible_snapshot_count"),
            4
        ).alias("avg_eligible_snapshots"),
        F.min("eligible_snapshot_count").alias("min_eligible_snapshots"),
        F.max("eligible_snapshot_count").alias("max_eligible_snapshots")
    )
    .orderBy("policy_target")
)

display(target_eligibility_summary_df)

# COMMAND ----------

# DBTITLE 1,quantify the original population properly
# COMMAND ----------
# Original 12-snapshot population prevalence

source_population_summary = (
    source_df
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("policy_id").alias("unique_policies"),
        F.sum("target").alias("positives"),
    )
    .withColumn(
        "negatives",
        F.col("rows") - F.col("positives")
    )
    .withColumn(
        "target_rate_pct",
        F.round(
            F.col("positives") / F.col("rows") * 100,
            4
        )
    )
)

display(source_population_summary)

# COMMAND ----------

# COMMAND ----------
# Validate policy-level target definition against source population

source_policy_target_df = (
    source_df
    .groupBy("policy_id")
    .agg(
        F.max("target").alias("source_policy_target")
    )
)

policy_target_validation_df = (
    manifest_df
    .select("policy_id", "policy_target")
    .join(
        source_policy_target_df,
        "policy_id",
        "inner"
    )
)

display(
    policy_target_validation_df
    .groupBy(
        "policy_target",
        "source_policy_target"
    )
    .count()
    .orderBy(
        "policy_target",
        "source_policy_target"
    )
)

target_mismatches = (
    policy_target_validation_df
    .filter(
        F.col("policy_target") !=
        F.col("source_policy_target")
    )
    .count()
)

print(f"Policy target mismatches: {target_mismatches:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 5: Smoke vs full input switch

# COMMAND ----------

# COMMAND ----------
# Select modelling inputs: smoke test or full training

RUN_MODE = "smoke"  # "smoke" or "full"
SMOKE_TEST_ROWS = 1000

assert RUN_MODE in {"smoke", "full"}

if RUN_MODE == "smoke":
    train_df = train_full_df.orderBy(
        F.xxhash64("policy_id", F.lit(RANDOM_SEED))
    ).limit(SMOKE_TEST_ROWS)

    validation_df = validation_full_df.orderBy(
        F.xxhash64("policy_id", F.lit(RANDOM_SEED))
    ).limit(SMOKE_TEST_ROWS)

    test_df = test_full_df.orderBy(
        F.xxhash64("policy_id", F.lit(RANDOM_SEED))
    ).limit(SMOKE_TEST_ROWS)
else:
    train_df = train_full_df
    validation_df = validation_full_df
    test_df = test_full_df

print(f"Run mode: {RUN_MODE}")
print(f"Train rows: {train_df.count():,}")
print(f"Validation rows: {validation_df.count():,}")
print(f"Test rows: {test_df.count():,}")

# COMMAND ----------

# COMMAND ----------
# Validate smoke-test target representation

for name, df in {
    "Train": train_df,
    "Validation": validation_df,
    "Test": test_df,
}.items():
    target_counts = {
        row["target"]: row["count"]
        for row in df.groupBy("target").count().collect()
    }

    print(
        f"{name}: "
        f"target 0 = {target_counts.get(0, 0):,}, "
        f"target 1 = {target_counts.get(1, 0):,}"
    )

    assert target_counts.get(0, 0) > 0
    assert target_counts.get(1, 0) > 0

print("Smoke-test target checks passed")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 6: RFC feature contract and preprocessing

# COMMAND ----------

# COMMAND ----------
# RFC feature contract and preprocessing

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

rfc_train_df = train_df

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

prepared_schema = (
    prepare_rfc_features(rfc_train_df)
    .limit(0)
    .columns
)

missing_features = (
    set(active_feature_columns)
    - set(prepared_schema)
)

assert not missing_features, (
    f"Missing prepared model features: "
    f"{sorted(missing_features)}"
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
            onehot_columns,
        ),
        (
            "numeric",
            "passthrough",
            numeric_pipeline_columns,
        ),
    ],
    remainder="drop",
    sparse_threshold=0.3,
)

print("RFC feature contract and preprocessing: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 7: Prepare and collect modelling datasets

# COMMAND ----------

# COMMAND ----------
# Prepare Spark datasets for modelling
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_COLUMNS = active_feature_columns + ["target"]

def prepare_model_dataset(df):
    return (
        prepare_rfc_features(df)
        .select(*MODEL_COLUMNS)
    )

train_model_df = prepare_model_dataset(train_df)
validation_model_df = prepare_model_dataset(validation_df)
test_model_df = prepare_model_dataset(test_df)

print("Train model rows:", train_model_df.count())
print("Validation model rows:", validation_model_df.count())
print("Test model rows:", test_model_df.count())

# COMMAND ----------
# Collect smoke-test datasets to Pandas

train_pd = train_model_df.toPandas()
validation_pd = validation_model_df.toPandas()
test_pd = test_model_df.toPandas()

X_train = train_pd[active_feature_columns]
y_train = train_pd["target"].astype(int)

X_validation = validation_pd[active_feature_columns]
y_validation = validation_pd["target"].astype(int)

X_test = test_pd[active_feature_columns]
y_test = test_pd["target"].astype(int)

assert len(X_train) == len(y_train) == 1000
assert len(X_validation) == len(y_validation) == 1000
assert len(X_test) == len(y_test) == 1000

print("Train:", X_train.shape, y_train.value_counts().sort_index().to_dict())
print("Validation:", X_validation.shape, y_validation.value_counts().sort_index().to_dict())
print("Test:", X_test.shape, y_test.value_counts().sort_index().to_dict())
print("Smoke-test Pandas collection: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 8: Baseline model

# COMMAND ----------

# COMMAND ----------
# MLflow experiment setup

import mlflow

mlflow_experiment = (
    "/Users/nadeep.silva@bupa.com.au/"
    "RFC2026/rfc_smoke_train"
)

mlflow.set_experiment(mlflow_experiment)
mlflow.autolog(disable=True)

print(f"MLflow experiment: {mlflow_experiment}")
print("MLflow experiment setup: PASS")

# COMMAND ----------

# DBTITLE 1,Define pipeline
# COMMAND ----------
# Baseline XGBoost model

RAW_THRESHOLD = 0.5

model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "classifier",
        XGBClassifier(
            objective="binary:logistic",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=42,
            n_jobs=16,
        ),
    ),
])

print("Training baseline model...")

model.fit(X_train, y_train)

validation_raw_scores = model.predict_proba(X_validation)[:, 1]

print("Baseline model training: PASS")
print(f"Validation predictions: {len(validation_raw_scores):,}")
print(
    f"Validation probability range: "
    f"{validation_raw_scores.min():.6f} - "
    f"{validation_raw_scores.max():.6f}"
)

# COMMAND ----------

# COMMAND ----------
# Baseline MLflow run

with mlflow.start_run(run_name=f"rfc_baseline_{RUN_MODE}") as run:
    mlflow.log_params({
        "run_mode": RUN_MODE,
        "random_seed": RANDOM_SEED,
        "train_table": train_table,
        "validation_table": validation_table,
        "test_table": test_table,
        "train_rows": len(X_train),
        "validation_rows": len(X_validation),
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "active_feature_count": len(active_feature_columns),
    })

    model.fit(X_train, y_train)

    validation_raw_scores = model.predict_proba(
        X_validation
    )[:, 1]

    mlflow.sklearn.log_model(model, name="model")

    print(f"MLflow run ID: {run.info.run_id}")
    print("Baseline model training: PASS")
    print(
        f"Validation predictions: "
        f"{len(validation_raw_scores):,}"
    )
    print(
        f"Validation probability range: "
        f"{validation_raw_scores.min():.6f} - "
        f"{validation_raw_scores.max():.6f}"
    )

# COMMAND ----------

# COMMAND ----------
# Baseline validation evaluation

validation_metrics = {
    "ROC-AUC": roc_auc_score(y_validation,validation_raw_scores),
    "PR-AUC": average_precision_score(y_validation,validation_raw_scores),
}

for metric_name, metric_value in validation_metrics.items():
    print(f"{metric_name}: {metric_value:.6f}")

print("Baseline validation evaluation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 9: Deterministic Train negative sampling

# COMMAND ----------

# COMMAND ----------
# Deterministic Train negative sampling
# Keep all positives and a configurable percentage of negatives

NEGATIVE_SAMPLE_PCT = 10.0
negative_sampling_rate = NEGATIVE_SAMPLE_PCT / 100.0

assert 0 < negative_sampling_rate <= 1

train_positive_df = train_full_df.filter(F.col("target") == 1)

train_negative_df = train_full_df.filter(F.col("target") == 0)

positive_count = train_positive_df.count()
negative_count = train_negative_df.count()

negative_sample_count = int(round(negative_count * negative_sampling_rate))

train_negative_sampled_df = (
    train_negative_df
    .withColumn("_sampling_hash",
        F.xxhash64(
            F.col("policy_id"),
            F.lit(RANDOM_SEED)))
    .orderBy(F.col("_sampling_hash"),F.col("policy_id"))
    .limit(negative_sample_count)
    .drop("_sampling_hash")
)

train_sampled_full_df = (train_positive_df.unionByName(train_negative_sampled_df))

sampled_positive_count = train_sampled_full_df.filter(F.col("target") == 1).count()
sampled_negative_count = train_sampled_full_df.filter(F.col("target") == 0).count()
sampled_total_count = (sampled_positive_count + sampled_negative_count)

assert sampled_positive_count == positive_count
assert sampled_negative_count == negative_sample_count

print(f"Negative sampling rate: {negative_sampling_rate:.2%}")
print(f"Original Train positives: {positive_count:,}")
print(f"Original Train negatives: {negative_count:,}")
print(f"Sampled Train positives: {sampled_positive_count:,}")
print(f"Sampled Train negatives: {sampled_negative_count:,}")
print(f"Sampled Train rows: {sampled_total_count:,}")
print(
    f"Sampled Train target rate: "
    f"{sampled_positive_count / sampled_total_count:.4%}"
)
print("Deterministic Train negative sampling: PASS")

# COMMAND ----------

RUN_MODE = "full"

# COMMAND ----------

# DBTITLE 1,Run mode set up - SMOKE FULL
# COMMAND ----------
# Wire modelling datasets for smoke or full training

if RUN_MODE == "smoke":
    modelling_train_df = train_df
    modelling_validation_df = validation_df
    modelling_test_df = test_df

elif RUN_MODE == "full":
    modelling_train_df = train_sampled_full_df
    modelling_validation_df = validation_full_df
    modelling_test_df = test_full_df

else:
    raise ValueError(
        f"Unsupported RUN_MODE: {RUN_MODE}"
    )

print(f"Run mode: {RUN_MODE}")
print(f"Negative sampling rate: {negative_sampling_rate:.2%}")
print(f"Train rows: {modelling_train_df.count():,}")
print(f"Validation rows: {modelling_validation_df.count():,}")
print(f"Test rows: {modelling_test_df.count():,}")

# COMMAND ----------

# DBTITLE 1,point feature preparation at the wired datasets
# COMMAND ----------
# Prepare selected modelling datasets

train_model_df = prepare_model_dataset(modelling_train_df)
validation_model_df = prepare_model_dataset(modelling_validation_df)
test_model_df = prepare_model_dataset(modelling_test_df)

print(f"Train model rows: {train_model_df.count():,}")
print(f"Validation model rows: {validation_model_df.count():,}")
print(f"Test model rows: {test_model_df.count():,}")

# COMMAND ----------

# DBTITLE 1,Next step: fix the collection layer for the full run


# COMMAND ----------

# MAGIC %md
# MAGIC # Step 11: Clean deterministic collection functions

# COMMAND ----------

# COMMAND ----------
# Deterministic Spark-to-Pandas collection functions

from pyspark.sql.types import DecimalType

def add_batch_id(df: DataFrame,batch_column: str,batch_count: int,) -> DataFrame:
    if batch_count <= 0:
        raise ValueError("batch_count must be greater than 0")

    return df.withColumn(
        batch_column,
        F.pmod(
            F.xxhash64(
                F.col("policy_id"),
                F.lit(RANDOM_SEED),),
            F.lit(batch_count),
            ),
    )

def prepare_pandas_batch(    df: DataFrame,) -> tuple[pd.DataFrame, np.ndarray]:
    prepared_df = (prepare_rfc_features(df)
        .select(*active_feature_columns, "target"))

    decimal_columns = [field.name for field in prepared_df.schema.fields if isinstance(field.dataType, DecimalType)
    ]

    if decimal_columns:
        prepared_df = prepared_df.select(
            *[
                F.col(column).cast("double").alias(column)
                if column in decimal_columns
                else F.col(column)
                for column in prepared_df.columns
            ]
        )

    batch_pdf = prepared_df.toPandas()

    X_batch = batch_pdf[active_feature_columns].copy()
    y_batch = batch_pdf["target"].to_numpy(dtype=np.int8)

    for column in numeric_pipeline_columns:
        X_batch[column] = (pd.to_numeric(X_batch[column],errors="coerce",).astype(np.float32))

    remaining_object_columns = set(X_batch.select_dtypes(include=["object"]).columns)

    assert remaining_object_columns == set(onehot_columns), ("Unexpected object columns: "
        f"{sorted(remaining_object_columns - set(onehot_columns))}")

    return X_batch, y_batch

print("Deterministic collection functions: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 12: Collect Train

# COMMAND ----------

# COMMAND ----------
# Full-run collection configuration

collection_batches = 10
evaluation_batches = 10

assert collection_batches > 0
assert evaluation_batches > 0

print(f"Train collection batches: {collection_batches}")
print(f"Evaluation batches: {evaluation_batches}")

# COMMAND ----------

# COMMAND ----------
# Collect Train into Pandas

active_collection_batches = (
    1
    if RUN_MODE == "smoke"
    else collection_batches
)

batched_train_df = add_batch_id(
    modelling_train_df,
    "_collection_batch",
    active_collection_batches,
)

X_train_parts = []
y_train_parts = []

for batch_id in range(active_collection_batches):
    X_part, y_part = prepare_pandas_batch(batched_train_df.filter(F.col("_collection_batch") == batch_id))

    X_train_parts.append(X_part)
    y_train_parts.append(y_part)

    print(f"Training batch "f"{batch_id + 1}/{active_collection_batches}: "f"{len(y_part):,} rows")

X_train = pd.concat(X_train_parts, ignore_index=True,)
y_train = np.concatenate(y_train_parts)

del X_train_parts, y_train_parts
gc.collect()

assert len(X_train) == len(y_train)
assert len(X_train) == modelling_train_df.count()
assert list(X_train.columns) == active_feature_columns
assert set(np.unique(y_train)) == {0, 1}

print(
    f"Train collection: {X_train.shape}, "
    f"{dict(zip(*np.unique(y_train, return_counts=True)))}"
)
print("Train Pandas collection: PASS")

# COMMAND ----------

# DBTITLE 1,Next  need to collect Validation only.
# COMMAND ----------
# Collect Validation into Pandas

active_evaluation_batches = (1 if RUN_MODE == "smoke"  else evaluation_batches)

batched_validation_df = add_batch_id(modelling_validation_df,"_evaluation_batch",    active_evaluation_batches,)

X_validation_parts = []
y_validation_parts = []

for batch_id in range(active_evaluation_batches):
    X_part, y_part = prepare_pandas_batch(
        batched_validation_df.filter(
            F.col("_evaluation_batch") == batch_id
        )
    )

    X_validation_parts.append(X_part)
    y_validation_parts.append(y_part)

    print(
        f"Validation batch "
        f"{batch_id + 1}/{active_evaluation_batches}: "
        f"{len(y_part):,} rows"
    )

X_validation = pd.concat(    X_validation_parts,    ignore_index=True,)
y_validation = np.concatenate(    y_validation_parts)

del X_validation_parts, y_validation_parts
gc.collect()

assert len(X_validation) == len(y_validation)
assert len(X_validation) == modelling_validation_df.count()
assert list(X_validation.columns) == active_feature_columns
assert set(np.unique(y_validation)) == {0, 1}

print(
    f"Validation collection: {X_validation.shape}, "
    f"{dict(zip(*np.unique(y_validation, return_counts=True)))}"
)
print("Validation Pandas collection: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC - Next step
# MAGIC - Now reconnect the full original evaluation contract:

# COMMAND ----------

# COMMAND ----------
# Baseline evaluation functions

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
    prevalence = float(np.mean(y_true))

    if prevalence <= 0:
        raise ValueError("Lift requires positive observations.")

    top_count = max(1,int(np.ceil(len(y_true) * pct / 100)),)
    top_indices = np.argsort( -scores,kind="stable",)[:top_count]

    return float(np.mean(y_true[top_indices]) / prevalence)

def evaluate_scores(y_true: np.ndarray, raw_scores: np.ndarray, negative_sampling_rate: float,) -> dict[str, float]:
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



# COMMAND ----------

# COMMAND ----------
# Baseline training and Validation evaluation

baseline_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "classifier",
        XGBClassifier(
            objective="binary:logistic",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=16,
        ),
    ),
])

with mlflow.start_run(run_name=f"rfc_baseline_{RUN_MODE}") as run:
    baseline_model.fit(X_train,y_train,)

    validation_raw_scores = (baseline_model.predict_proba(X_validation)[:, 1])

    validation_metrics = evaluate_scores(y_validation,validation_raw_scores,negative_sampling_rate,)

    mlflow.log_params({
        "run_mode": RUN_MODE,
        "random_seed": RANDOM_SEED,
        "negative_sampling_rate": negative_sampling_rate,
        "train_rows": len(X_train),
        "validation_rows": len(X_validation),
        "active_feature_count": len(active_feature_columns),
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
    })

    mlflow.log_metrics({
        "validation_roc_auc":            validation_metrics["ROC-AUC"],
        "validation_pr_auc":            validation_metrics["PR-AUC"],
        "validation_precision_raw_0_5":            validation_metrics["Precision @ raw 0.5"],
        "validation_recall_raw_0_5":            validation_metrics["Recall @ raw 0.5"],
        "validation_f1_raw_0_5":            validation_metrics["F1 @ raw 0.5"],
        "validation_lift_top_01":            validation_metrics["Lift @ Top 1%"],
        "validation_lift_top_05":            validation_metrics["Lift @ Top 5%"],
        "validation_lift_top_10":            validation_metrics["Lift @ Top 10%"],
        "validation_lift_top_20":            validation_metrics["Lift @ Top 20%"],
    })

    mlflow.sklearn.log_model(baseline_model,artifact_path="model",)

    print(f"MLflow run ID: {run.info.run_id}")

for metric_name in METRIC_ORDER:
    print(f"{metric_name}: "
        f"{validation_metrics[metric_name]:.6f}")

print("Baseline MLflow evaluation: PASS")

# COMMAND ----------

def prepare_pandas_batch(
    df: DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Prepare a Spark batch using all active or explicitly selected features."""

    if feature_columns is None:
        feature_columns = active_feature_columns

    unknown_features = sorted(set(feature_columns) - set(active_feature_columns)    )

    if unknown_features:
        raise ValueError(f"Features outside the active contract: {unknown_features}")

    prepared_df = (prepare_rfc_features(df).select(*feature_columns, "target")    )

    decimal_columns = [field.name for field in prepared_df.schema.fields if isinstance(field.dataType, DecimalType)    ]

    if decimal_columns:
        prepared_df = prepared_df.select(
            *[
                F.col(column).cast("double").alias(column)
                if column in decimal_columns
                else F.col(column)
                for column in prepared_df.columns
            ]
        )

    batch_pdf = prepared_df.toPandas()
    X_batch = batch_pdf[feature_columns].copy()
    y_batch = batch_pdf[ "target" ].to_numpy(dtype=np.int8)

    selected_numeric_columns = [column for column in numeric_pipeline_columns if column in feature_columns ]

    for column in selected_numeric_columns:
        X_batch[column] = (pd.to_numeric(X_batch[column], errors="coerce", ).astype(np.float32) )

    selected_onehot_columns = [ column for column in onehot_columns if column in feature_columns ]

    remaining_object_columns = set( X_batch.select_dtypes(include=["object"]).columns)

    assert remaining_object_columns == set(selected_onehot_columns), ("Unexpected object columns: "f"{sorted(remaining_object_columns - set(selected_onehot_columns))}")

    return X_batch, y_batch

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

# MAGIC %md
# MAGIC # Step 13: HPO preprocessing with 175 selected features

# COMMAND ----------

# COMMAND ----------
# HPO configuration

run_hpo = True

print(f"Run HPO: {run_hpo}")

# COMMAND ----------

# COMMAND ----------
# HPO preprocessing using 175 selected features

from scipy import sparse

if run_hpo:
    assert len(SELECTED_FEATURES) == 175, (
        f"Expected 175 selected features, "
        f"found {len(SELECTED_FEATURES)}"
    )

    assert len(SELECTED_FEATURES) == len(
        set(SELECTED_FEATURES)
    ), "SELECTED_FEATURES contains duplicates"

    missing_train_features = sorted(        set(SELECTED_FEATURES)        - set(X_train.columns)    )

    missing_validation_features = sorted(        set(SELECTED_FEATURES)        - set(X_validation.columns)    )
    
    assert not missing_train_features, (
        f"Selected features missing from Train: "
        f"{missing_train_features}"
    )

    assert not missing_validation_features, (
        f"Selected features missing from Validation: "
        f"{missing_validation_features}"
    )
    hpo_categorical_cols = [column for column in onehot_columns if column in SELECTED_FEATURES ]
    hpo_numeric_cols = [        column        for column in numeric_pipeline_columns        if column in SELECTED_FEATURES    ]

    assert set(hpo_categorical_cols + hpo_numeric_cols) == set(SELECTED_FEATURES), ("Selected features do not match the preprocessing groups")

    hpo_preprocessor = ColumnTransformer(
        transformers=[("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=True,),hpo_categorical_cols,),
            ("numeric","passthrough",hpo_numeric_cols,),],
        remainder="drop",
        sparse_threshold=0.3,)

    X_train_hpo = (hpo_preprocessor.fit_transform(X_train[SELECTED_FEATURES]))
    X_validation_hpo = (hpo_preprocessor.transform(X_validation[SELECTED_FEATURES]))
    y_train_hpo = y_train.copy()
    y_validation_hpo = y_validation.copy()

    if sparse.issparse(X_train_hpo):
        X_train_hpo = X_train_hpo.tocsr()

    if sparse.issparse(X_validation_hpo):
        X_validation_hpo = (X_validation_hpo.tocsr())

    assert X_train_hpo.shape[0] == len(y_train_hpo)
    assert X_validation_hpo.shape[0] == len(y_validation_hpo)
    assert X_train_hpo.shape[1] == (X_validation_hpo.shape[1])
    assert set(np.unique(y_train_hpo)) == {0, 1}
    assert set(np.unique(y_validation_hpo)) == {0, 1}

    print(        f"Selected raw features: "        f"{len(SELECTED_FEATURES)}"    )
    print(        f"Selected categorical features: "        f"{len(hpo_categorical_cols)}"    )
    print(        f"Selected numeric features: "        f"{len(hpo_numeric_cols)}"    )
    print(        f"Encoded HPO features: "        f"{X_train_hpo.shape[1]}"    )
    print(        f"HPO Train matrix: "        f"{X_train_hpo.shape}"    )
    print(        f"HPO Validation matrix: "        f"{X_validation_hpo.shape}"    )
    print("HPO preprocessing: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 14: HPO configuration

# COMMAND ----------

# COMMAND ----------
# HPO execution configuration

hpo_trial_count = 3
hpo_timeout_minutes = 30
hpo_early_stopping_rounds = 50
hpo_n_jobs = 16

assert hpo_trial_count > 0
assert hpo_timeout_minutes > 0
assert hpo_early_stopping_rounds > 0
assert hpo_n_jobs > 0

print(f"HPO trials: {hpo_trial_count}")
print(f"HPO timeout: {hpo_timeout_minutes} minutes")
print(f"HPO early stopping rounds: {hpo_early_stopping_rounds}")
print(f"HPO XGBoost jobs: {hpo_n_jobs}")
print("HPO configuration: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 15: Updated metric-key function

# COMMAND ----------

def metric_key(    split_name: str,    metric_name: str,) -> str:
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
# MAGIC # Step 16: HPO classifier and objective

# COMMAND ----------

# COMMAND ----------
# Optuna HPO classifier and objective

import time
import optuna

if run_hpo:

    def build_hpo_classifier(        trial: optuna.Trial,    ) -> XGBClassifier:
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
                "run_mode": RUN_MODE,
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

# MAGIC %md
# MAGIC # Step 17: Run Optuna with MLflow parent run

# COMMAND ----------

# COMMAND ----------
# Run Optuna HPO with MLflow parent run

if run_hpo:
    mlflow.set_experiment(
        mlflow_experiment
    )

    hpo_parent_run_name = (
        f"rfc_xgb_hpo_{RUN_MODE}"
        f"_neg_{NEGATIVE_SAMPLE_PCT:g}pct"
        f"_{len(SELECTED_FEATURES)}features"
    )

    with mlflow.start_run(        run_name=hpo_parent_run_name    ) as hpo_parent_run:

        hpo_parent_run_id = (            hpo_parent_run.info.run_id        )

        mlflow.log_params({
            "algorithm": "xgboost",
            "run_mode": RUN_MODE,
            "train_table": train_table,
            "validation_table": validation_table,
            "negative_sample_pct": NEGATIVE_SAMPLE_PCT,
            "negative_sampling_rate": negative_sampling_rate,
            "positive_sample_pct": 100,
            "selected_feature_count": len(SELECTED_FEATURES),
            "encoded_feature_count": X_train_hpo.shape[1],
            "train_rows": X_train_hpo.shape[0],
            "validation_rows": X_validation_hpo.shape[0],
            "trial_count_requested": hpo_trial_count,
            "objective_metric": "validation_pr_auc",
            "sampler": "TPESampler",
            "random_seed": RANDOM_SEED,
            "test_used_for_trial_selection": False,
            "early_stopping_rounds": hpo_early_stopping_rounds,
        })

        mlflow.log_dict(
            {
                "selected_features":SELECTED_FEATURES,
                "raw_feature_count":len(SELECTED_FEATURES),
                "encoded_feature_count":X_train_hpo.shape[1],
                "categorical_feature_count":len(hpo_categorical_cols),
                "numeric_feature_count":len(hpo_numeric_cols),
            },
            "hpo/selected_features.json",
        )

        hpo_study = optuna.create_study(
            study_name=(
                f"rfc_xgb_hpo_"
                f"{RUN_MODE}_"
                f"neg_{NEGATIVE_SAMPLE_PCT:g}pct"
            ),
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )

        hpo_study.optimize(
            hpo_objective,
            n_trials=hpo_trial_count,
            timeout=(hpo_timeout_minutes * 60 ),
            gc_after_trial=True,
            show_progress_bar=True,
            catch=(Exception,),
        )

        completed_trials = [
            trial
            for trial in hpo_study.trials
            if trial.state
            == optuna.trial.TrialState.COMPLETE
        ]

        failed_trials = sum(trial.state == optuna.trial.TrialState.FAIL for trial in hpo_study.trials)

        mlflow.log_metrics({
            "completed_trials":float(len(completed_trials)),
            "failed_trials":float(failed_trials),
        })

        if not completed_trials:
            raise RuntimeError(
                "HPO finished without any "
                "successful trials. Inspect "
                "the child-run errors."
            )

        mlflow.log_metric("best_validation_pr_auc", float(hpo_study.best_value),)

        mlflow.log_dict(hpo_study.best_params, "hpo/best_params.json",)

        print(            "HPO parent run ID:",hpo_parent_run_id,)
        print(            "Completed trials:",len(completed_trials),)
        print(            "Failed trials:",failed_trials,)
        print(            "Best trial:",hpo_study.best_trial.number,)
        print(            "Best Validation PR-AUC:",hpo_study.best_value,)
        print(            "Best parameters:",hpo_study.best_params,)
        print("Optuna HPO: PASS")

# COMMAND ----------

best_hpo_params = dict(hpo_study.best_params)

best_iteration = int(
    hpo_study.best_trial.user_attrs["best_iteration"]
)

selected_n_estimators = best_iteration + 1

# Replace Optuna's original n_estimators with the
# boosting rounds selected by early stopping
best_hpo_params["n_estimators"] = selected_n_estimators

selected_model = XGBClassifier(
    objective="binary:logistic",
    **best_hpo_params,
    tree_method="hist",
    eval_metric="aucpr",
    random_state=RANDOM_SEED,
    n_jobs=hpo_n_jobs,
)

selected_model.fit(X_train_hpo,y_train_hpo,verbose=False,)
selected_validation_scores = (selected_model.predict_proba(X_validation_hpo)[:, 1])
selected_validation_metrics = evaluate_scores(y_validation_hpo,selected_validation_scores,negative_sampling_rate,)

print(f"Best Optuna trial: {hpo_study.best_trial.number}")
print(f"Best trial iteration: {best_iteration}")
print(f"Selected n_estimators: {selected_n_estimators}")

for metric_name in METRIC_ORDER:
    print(
        f"{metric_name}: "
        f"{selected_validation_metrics[metric_name]:.6f}"
    )

print("Selected model Validation evaluation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 18: Collect full Test

# COMMAND ----------

# COMMAND ----------
# Collect Test into Pandas using selected HPO features only

batched_test_df = add_batch_id(
    modelling_test_df,
    "_test_batch",
    evaluation_batches,
)

X_test_parts = []
y_test_parts = []

for batch_id in range(evaluation_batches):
    X_part, y_part = prepare_pandas_batch(
        batched_test_df.filter(
            F.col("_test_batch") == batch_id
        ),
        feature_columns=SELECTED_FEATURES,
    )

    X_test_parts.append(X_part)
    y_test_parts.append(y_part)

    print(
        f"Test batch "
        f"{batch_id + 1}/{evaluation_batches}: "
        f"{len(y_part):,} rows"
    )

X_test_selected = pd.concat(
    X_test_parts,
    ignore_index=True,
)

y_test = np.concatenate(
    y_test_parts
)

del X_test_parts, y_test_parts
gc.collect()

assert len(X_test_selected) == len(y_test)
assert len(X_test_selected) == modelling_test_df.count()
assert list(X_test_selected.columns) == SELECTED_FEATURES
assert set(np.unique(y_test)) == {0, 1}

print(
    f"Test collection: "
    f"{X_test_selected.shape}, "
    f"{dict(zip(*np.unique(y_test, return_counts=True)))}"
)
print("Test Pandas collection: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 19: Transform Test using the fitted HPO preprocessor

# COMMAND ----------

# COMMAND ----------
# Transform Test using Train-fitted HPO preprocessor

X_test_hpo = hpo_preprocessor.transform(
    X_test_selected
)

if sparse.issparse(X_test_hpo):
    X_test_hpo = X_test_hpo.tocsr()

assert X_test_hpo.shape[0] == len(y_test)
assert X_test_hpo.shape[1] == X_train_hpo.shape[1]

print(f"HPO Test matrix: {X_test_hpo.shape}")
print("Test preprocessing: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 20: Final selected-model Test scoring

# COMMAND ----------

# COMMAND ----------
# Final holdout Test evaluation

test_raw_scores = selected_model.predict_proba(
    X_test_hpo
)[:, 1]

test_metrics = evaluate_scores(
    y_test,
    test_raw_scores,
    negative_sampling_rate,
)

print("Selected Model Test Metrics")

for metric_name in METRIC_ORDER:
    print(
        f"{metric_name}: "
        f"{test_metrics[metric_name]:.6f}"
    )

print(
    f"Test probability range: "
    f"{test_raw_scores.min():.6f} - "
    f"{test_raw_scores.max():.6f}"
)

print("Final Test evaluation: PASS")

# COMMAND ----------

# COMMAND ----------
# Final selected-model Test evaluation

test_raw_scores = selected_model.predict_proba(
    X_test_hpo
)[:, 1]

test_metrics = evaluate_scores(
    y_test,
    test_raw_scores,
    negative_sampling_rate,
)

print("Selected Model Test Metrics")

for metric_name in METRIC_ORDER:
    print(
        f"{metric_name}: "
        f"{test_metrics[metric_name]:.6f}"
    )

print(
    f"Test probability range: "
    f"{test_raw_scores.min():.6f} - "
    f"{test_raw_scores.max():.6f}"
)

print("Final Test evaluation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Next critical step: Stage 2 calibration

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 21: Build Stage 2 calibration datasets
# MAGIC

# COMMAND ----------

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

stage2_test_df = (
    stage2_source_df
    .filter(F.col("dataset") == "test")
    .drop("dataset")
)

stage2_summary_df = (
    stage2_source_df
    .filter(
        F.col("dataset").isin(
            "validation",
            "test",
        )
    )
    .groupBy("dataset")
    .agg(
        F.count("*").alias("snapshot_rows"),
        F.countDistinct("policy_id").alias(
            "unique_policies"
        ),
        F.sum("target").alias("positives"),
    )
    .withColumn(
        "negatives",
        F.col("snapshot_rows")
        - F.col("positives"),
    )
    .withColumn(
        "target_rate_pct",
        F.round(
            F.col("positives")
            / F.col("snapshot_rows")
            * 100,
            4,
        ),
    )
    .orderBy("dataset")
)

display(stage2_summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 22: Validate monthly representation

# COMMAND ----------

# MAGIC %md
# MAGIC Acceptance criteria
# MAGIC Validation and Test include snapshot rows only for their assigned policies.
# MAGIC Policy counts should reconcile to:
# MAGIC Validation: 182,888 unique policies
# MAGIC Test: 203,246 unique policies
# MAGIC Both contain positive and negative snapshot rows.
# MAGIC All 12 snapshots should be represented.
# MAGIC Validation and Test monthly rates should be broadly consistent, but they do not have to be identical.

# COMMAND ----------

# COMMAND ----------
# Validate Stage 2 monthly policy-snapshot populations

# What this establishes
# The first output tells us the actual policy-snapshot prevalence for:
# Stage 2 calibration population: Validation policies
# Final Stage 2 assessment population: Test policies

stage2_monthly_summary_df = (
    stage2_source_df
    .filter(
        F.col("dataset").isin(
            "validation",
            "test",
        )
    )
    .groupBy(
        "dataset",
        "effective_dttm",
    )
    .agg(
        F.count("*").alias("snapshot_rows"),
        F.countDistinct("policy_id").alias(
            "unique_policies"
        ),
        F.sum("target").alias("positives"),
    )
    .withColumn(
        "negatives",
        F.col("snapshot_rows")
        - F.col("positives"),
    )
    .withColumn(
        "target_rate_pct",
        F.round(
            F.col("positives")
            / F.col("snapshot_rows")
            * 100,
            4,
        ),
    )
    .orderBy(
        "dataset",
        "effective_dttm",
    )
)

display(stage2_monthly_summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 23: Batch-score Stage 2 Validation

# COMMAND ----------

# COMMAND ----------
# Score Stage 2 Validation policy-snapshot population

stage2_scoring_batches = 20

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

    batch_keys_pdf = (
        batch_df
        .select(
            "policy_id",
            "effective_dttm",
        )
        .toPandas()
    )

    X_part, y_part = prepare_pandas_batch(
        batch_df,
        feature_columns=SELECTED_FEATURES,
    )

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

assert (
    stage2_validation_scores_pd[
        "policy_id"
    ].nunique()
    == 182888
)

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

# <!-- Expected checkpoints
# Rows: 1,993,534
# Policies: 182,888
# Observed prevalence: 3.1637%
# All raw and Stage 1 scores finite and within [0, 1]
# The mean Stage 1 score does not need to equal 3.1637%. Its difference from observed prevalence will quantify the remaining Stage 2 calibration gap.
# After this passes, the next cell will fit and compare:
# Platt scaling using LogisticRegression
# Isotonic regression
# Both will be fitted only on Stage 2 Validation. We will select the method using cross-validation within Validation before scoring the Stage 2 Test population. -->

# COMMAND ----------

# MAGIC %md
# MAGIC # - Step 24: Compare Stage 2 calibration methods

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC - Use policy-grouped cross-validation to compare:
# MAGIC - Platt scaling: safer/smoother
# MAGIC - Isotonic regression: more flexible, but can overfit
# MAGIC - We'll judge primarily by Brier score and Log Loss.

# COMMAND ----------

# COMMAND ----------
# Compare Stage 2 calibration methods using policy-grouped CV

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, log_loss

stage2_cv_folds = 5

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
# MAGIC # Next step: monthly out-of-fold calibration stability

# COMMAND ----------

# COMMAND ----------
# Compare Stage 2 calibration stability by snapshot

stage2_calibration_results_pd = (
    stage2_validation_scores_pd[
        [
            "effective_dttm",
            "policy_id",
            "target",
            "stage1_score",
        ]
    ]
    .copy()
)

stage2_calibration_results_pd[
    "platt_score"
] = platt_oof_scores

stage2_calibration_results_pd[
    "isotonic_score"
] = isotonic_oof_scores

monthly_calibration_rows = []

for effective_dttm, month_df in (
    stage2_calibration_results_pd
    .groupby(
        "effective_dttm",
        sort=True,
    )
):
    month_y = month_df[
        "target"
    ].to_numpy(dtype=np.int8)

    month_stage1 = month_df[
        "stage1_score"
    ].to_numpy(dtype=np.float64)

    month_platt = month_df[
        "platt_score"
    ].to_numpy(dtype=np.float64)

    month_isotonic = month_df[
        "isotonic_score"
    ].to_numpy(dtype=np.float64)

    monthly_calibration_rows.append({
        "effective_dttm": effective_dttm,
        "rows": len(month_df),
        "observed_rate": month_y.mean(),
        "mean_stage1_score": month_stage1.mean(),
        "mean_platt_score": month_platt.mean(),
        "mean_isotonic_score": month_isotonic.mean(),
        "stage1_brier": brier_score_loss(
            month_y,
            month_stage1,
        ),
        "platt_brier": brier_score_loss(
            month_y,
            month_platt,
        ),
        "isotonic_brier": brier_score_loss(
            month_y,
            month_isotonic,
        ),
        "stage1_logloss": log_loss(
            month_y,
            month_stage1,
            labels=[0, 1],
        ),
        "platt_logloss": log_loss(
            month_y,
            month_platt,
            labels=[0, 1],
        ),
        "isotonic_logloss": log_loss(
            month_y,
            month_isotonic,
            labels=[0, 1],
        ),
    })

monthly_calibration_pd = pd.DataFrame(
    monthly_calibration_rows
)

for column in [
    "observed_rate",
    "mean_stage1_score",
    "mean_platt_score",
    "mean_isotonic_score",
]:
    monthly_calibration_pd[
        f"{column}_pct"
    ] = (
        monthly_calibration_pd[column]
        * 100
    )

display(
    spark.createDataFrame(
        monthly_calibration_pd
    )
    .select(
        "effective_dttm",
        "rows",
        "observed_rate_pct",
        "mean_stage1_score_pct",
        "mean_platt_score_pct",
        "mean_isotonic_score_pct",
        "stage1_brier",
        "platt_brier",
        "isotonic_brier",
        "stage1_logloss",
        "platt_logloss",
        "isotonic_logloss",
    )
    .orderBy("effective_dttm")
)

print(
    "Months where isotonic Brier beats Platt:",
    int(
        (
            monthly_calibration_pd[
                "isotonic_brier"
            ]
            < monthly_calibration_pd[
                "platt_brier"
            ]
        ).sum()
    ),
    "/ 12",
)

print(
    "Months where isotonic Log Loss beats Platt:",
    int(
        (
            monthly_calibration_pd[
                "isotonic_logloss"
            ]
            < monthly_calibration_pd[
                "platt_logloss"
            ]
        ).sum()
    ),
    "/ 12",
)

print("Monthly Stage 2 calibration comparison: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 25: Fit final Stage 2 calibrator

# COMMAND ----------

# COMMAND ----------
# Fit final Stage 2 isotonic calibrator on all Validation snapshots

final_stage2_calibrator = IsotonicRegression(
    y_min=0.0,
    y_max=1.0,
    out_of_bounds="clip",
)

final_stage2_calibrator.fit(
    stage2_stage1_scores,
    stage2_y,
)

final_stage2_validation_scores = (
    final_stage2_calibrator.predict(
        stage2_stage1_scores
    )
)

final_stage2_validation_brier = (
    brier_score_loss(
        stage2_y,
        final_stage2_validation_scores,
    )
)

final_stage2_validation_logloss = (
    log_loss(
        stage2_y,
        final_stage2_validation_scores,
        labels=[0, 1],
    )
)

print("Selected Stage 2 method: isotonic")
print(
    f"Observed Validation prevalence: "
    f"{stage2_y.mean():.6f}"
)
print(
    f"Mean calibrated Validation score: "
    f"{final_stage2_validation_scores.mean():.6f}"
)
print(
    f"Stage 2 Validation Brier: "
    f"{final_stage2_validation_brier:.6f}"
)
print(
    f"Stage 2 Validation Log Loss: "
    f"{final_stage2_validation_logloss:.6f}"
)
print("Final Stage 2 calibrator fit: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 26: Score Stage 2 Test

# COMMAND ----------

# COMMAND ----------
# Score Stage 2 Test policy-snapshot population

stage2_test_batched_df = add_batch_id(
    stage2_test_df,
    "_stage2_batch",
    stage2_scoring_batches,
)

stage2_test_parts = []

for batch_id in range(stage2_scoring_batches):
    batch_df = stage2_test_batched_df.filter(
        F.col("_stage2_batch") == batch_id
    )

    batch_keys_pdf = (
        batch_df
        .select(
            "policy_id",
            "effective_dttm",
        )
        .toPandas()
    )

    X_part, y_part = prepare_pandas_batch(
        batch_df,
        feature_columns=SELECTED_FEATURES,
    )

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

    stage2_scores_part = (
        final_stage2_calibrator.predict(
            stage1_scores_part
        )
    )

    batch_result_pdf = batch_keys_pdf.copy()
    batch_result_pdf["target"] = y_part
    batch_result_pdf["raw_score"] = (
        raw_scores_part.astype(np.float32)
    )
    batch_result_pdf["stage1_score"] = (
        stage1_scores_part.astype(np.float32)
    )
    batch_result_pdf["stage2_score"] = (
        stage2_scores_part.astype(np.float32)
    )

    stage2_test_parts.append(
        batch_result_pdf
    )

    print(
        f"Stage 2 Test batch "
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
        stage2_scores_part,
        batch_result_pdf,
    )

    gc.collect()

stage2_test_scores_pd = pd.concat(
    stage2_test_parts,
    ignore_index=True,
)

del stage2_test_parts
gc.collect()

assert len(stage2_test_scores_pd) == (
    stage2_test_df.count()
)

assert (
    stage2_test_scores_pd["policy_id"].nunique()
    == 203246
)

assert set(
    stage2_test_scores_pd["target"].unique()
) == {0, 1}

assert (
    stage2_test_scores_pd[
        [
            "raw_score",
            "stage1_score",
            "stage2_score",
        ]
    ]
    .notna()
    .all()
    .all()
)

print(
    f"Stage 2 Test rows: "
    f"{len(stage2_test_scores_pd):,}"
)
print(
    f"Stage 2 Test policies: "
    f"{stage2_test_scores_pd['policy_id'].nunique():,}"
)
print("Stage 2 Test scoring: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC # Step 27: Final Test calibration assessment

# COMMAND ----------

# COMMAND ----------
# Final Stage 2 Test calibration assessment

stage2_test_y = (
    stage2_test_scores_pd["target"]
    .to_numpy(dtype=np.int8)
)

stage2_test_stage1_scores = (
    stage2_test_scores_pd["stage1_score"]
    .to_numpy(dtype=np.float64)
)

stage2_test_final_scores = (
    stage2_test_scores_pd["stage2_score"]
    .to_numpy(dtype=np.float64)
)

print("Stage 2 Test Calibration")
print(
    f"Observed prevalence: "
    f"{stage2_test_y.mean():.6f}"
)
print(
    f"Mean Stage 1 score: "
    f"{stage2_test_stage1_scores.mean():.6f}"
)
print(
    f"Mean Stage 2 score: "
    f"{stage2_test_final_scores.mean():.6f}"
)

print("\nStage 1")
print(
    f"Brier: "
    f"{brier_score_loss(stage2_test_y, stage2_test_stage1_scores):.6f}"
)
print(
    f"Log Loss: "
    f"{log_loss(stage2_test_y, stage2_test_stage1_scores, labels=[0, 1]):.6f}"
)

print("\nFinal Stage 2 Isotonic")
print(
    f"Brier: "
    f"{brier_score_loss(stage2_test_y, stage2_test_final_scores):.6f}"
)
print(
    f"Log Loss: "
    f"{log_loss(stage2_test_y, stage2_test_final_scores, labels=[0, 1]):.6f}"
)

print("Final Stage 2 Test evaluation: PASS")

# COMMAND ----------

# Remaining production tasks
# Log the exact final package:
# hpo_preprocessor
# selected_model
# negative_sampling_rate = 0.10
# final_stage2_calibrator
# SELECTED_FEATURES
# Add MLflow signature and input example.
# Record the new run ID and model URI programmatically.
# Save monthly calibration results as an MLflow artifact.
# Define monitoring for:
# monthly Brier and Log Loss;
# observed versus predicted prevalence;
# January and December calibration drift;
# feature and score drift.
# Ensure no legacy model URI is referenced.

# COMMAND ----------

# COMMAND ----------
# Final RFC model package logging

import sklearn
import xgboost
import optuna
import mlflow

from mlflow.models import infer_signature

FINAL_MODEL_STAGE = "selected_hpo_stage2_isotonic"

# Small representative input for MLflow signature / example
input_example = (
    X_train[SELECTED_FEATURES]
    .head(5)
    .copy()
)

# Signature for the raw 175-feature input -> Stage 2 probability contract
signature = infer_signature(
    input_example,
    np.asarray(
        final_stage2_calibrator.predict(
            correct_probabilities(
                selected_model.predict_proba(
                    hpo_preprocessor.transform(
                        input_example
                    )
                )[:, 1],
                negative_sampling_rate,
            )
        ),
        dtype=np.float64,
    ),
)

with mlflow.start_run(
    run_name=f"rfc_final_{RUN_MODE}_stage2_isotonic"
) as final_run:

    final_run_id = final_run.info.run_id

    # Core run configuration
    mlflow.log_params({
        "model_stage": FINAL_MODEL_STAGE,
        "run_mode": RUN_MODE,
        "batch_process_id": BATCH_PROCESS_ID,
        "random_seed": RANDOM_SEED,
        "source_table": source_table,
        "manifest_table": manifest_table,
        "train_table": train_table,
        "validation_table": validation_table,
        "test_table": test_table,
        "negative_sample_pct": NEGATIVE_SAMPLE_PCT,
        "negative_sampling_rate": negative_sampling_rate,
        "positive_sample_pct": 100,
        "selected_raw_feature_count": len(SELECTED_FEATURES),
        "encoded_feature_count": X_train_hpo.shape[1],
        "train_rows": len(y_train_hpo),
        "validation_rows": len(y_validation_hpo),
        "test_rows": len(y_test),
        "stage2_calibration_method": "isotonic",
        "stage2_validation_snapshot_rows": len(stage2_y),
        "stage2_test_snapshot_rows": len(stage2_test_y),
        "stage2_cv_folds": stage2_cv_folds,
        "test_used_for_model_selection": False,
        "test_used_for_calibrator_selection": False,
    })

    # Final selected XGBoost parameters
    mlflow.log_params({
        f"model_{key}": value
        for key, value in selected_model.get_params().items()
        if isinstance(
            value,
            (str, int, float, bool, type(None)),
        )
    })

    # Final independent unique-policy Test metrics
    mlflow.log_metrics({
        "test_roc_auc":
            float(test_metrics["ROC-AUC"]),
        "test_pr_auc":
            float(test_metrics["PR-AUC"]),
        "test_precision_raw_0_5":
            float(test_metrics["Precision @ raw 0.5"]),
        "test_recall_raw_0_5":
            float(test_metrics["Recall @ raw 0.5"]),
        "test_f1_raw_0_5":
            float(test_metrics["F1 @ raw 0.5"]),
        "test_lift_top_01":
            float(test_metrics["Lift @ Top 1%"]),
        "test_lift_top_05":
            float(test_metrics["Lift @ Top 5%"]),
        "test_lift_top_10":
            float(test_metrics["Lift @ Top 10%"]),
        "test_lift_top_20":
            float(test_metrics["Lift @ Top 20%"]),
        "test_stage1_corrected_brier":
            float(test_metrics["Stage 1 Corrected Brier"]),
        "test_stage1_corrected_log_loss":
            float(test_metrics["Stage 1 Corrected Log Loss"]),
    })

    # Final Stage 2 Test calibration metrics
    mlflow.log_metrics({
        "stage2_test_observed_prevalence":
            float(stage2_test_y.mean()),
        "stage2_test_mean_stage1_score":
            float(stage2_test_stage1_scores.mean()),
        "stage2_test_mean_final_score":
            float(stage2_test_final_scores.mean()),
        "stage2_test_stage1_brier":
            float(
                brier_score_loss(
                    stage2_test_y,
                    stage2_test_stage1_scores,
                )
            ),
        "stage2_test_stage1_log_loss":
            float(
                log_loss(
                    stage2_test_y,
                    stage2_test_stage1_scores,
                    labels=[0, 1],
                )
            ),
        "stage2_test_final_brier":
            float(
                brier_score_loss(
                    stage2_test_y,
                    stage2_test_final_scores,
                )
            ),
        "stage2_test_final_log_loss":
            float(
                log_loss(
                    stage2_test_y,
                    stage2_test_final_scores,
                    labels=[0, 1],
                )
            ),
    })

    # Exact feature and probability-correction contract
    mlflow.log_dict(
        {
            "selected_features": SELECTED_FEATURES,
            "selected_raw_feature_count":
                len(SELECTED_FEATURES),
            "encoded_feature_count":
                X_train_hpo.shape[1],
            "negative_sampling_rate":
                negative_sampling_rate,
            "stage1_method":
                "negative undersampling prior correction",
            "stage2_method":
                "isotonic regression",
        },
        "model_contract/scoring_contract.json",
    )

    # Package versions
    mlflow.log_dict(
        {
            "mlflow": mlflow.__version__,
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
            "optuna": optuna.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "environment/package_versions.json",
    )

    # Monthly Stage 2 validation evidence
    mlflow.log_table(
        data=monthly_calibration_pd,
        artifact_file=(
            "calibration/"
            "monthly_validation_calibration.json"
        ),
    )

    # Persist each exact fitted component
    mlflow.sklearn.log_model(
        hpo_preprocessor,
        name="hpo_preprocessor",
        input_example=input_example,
    )

    mlflow.xgboost.log_model(
        selected_model,
        name="selected_xgboost_model",
    )

    mlflow.sklearn.log_model(
        final_stage2_calibrator,
        name="stage2_isotonic_calibrator",
    )

    # Log the end-to-end scoring signature separately
    mlflow.log_dict(
        {
            "input_columns": SELECTED_FEATURES,
            "output_column": "probability",
            "scoring_order": [
                "hpo_preprocessor",
                "selected_xgboost_model",
                "stage1_negative_sampling_correction",
                "stage2_isotonic_calibrator",
            ],
        },
        "model_contract/component_order.json",
    )

print("Final RFC package logging: PASS")
print(f"Final MLflow run ID: {final_run_id}")
print(
    "Final MLflow run URI: "
    f"runs:/{final_run_id}"
)
print(
    "Selected XGBoost URI: "
    f"runs:/{final_run_id}/selected_xgboost_model"
)
print(
    "HPO preprocessor URI: "
    f"runs:/{final_run_id}/hpo_preprocessor"
)
print(
    "Stage 2 calibrator URI: "
    f"runs:/{final_run_id}/stage2_isotonic_calibrator"
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Final end-to-end PyFunc

# COMMAND ----------

# MAGIC %md
# MAGIC 175 raw features → preprocessor → XGBoost → Stage 1 correction → isotonic → final probability

# COMMAND ----------

# COMMAND ----------
# End-to-end RFC PyFunc model

import mlflow
import pandas as pd
import numpy as np

from mlflow.models import infer_signature

class RFCModelWrapper(mlflow.pyfunc.PythonModel):

    def __init__(
        self,
        preprocessor,
        classifier,
        stage2_calibrator,
        selected_features,
        negative_sampling_rate,
    ):
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.stage2_calibrator = stage2_calibrator
        self.selected_features = list(selected_features)
        self.negative_sampling_rate = float(
            negative_sampling_rate
        )

    def predict(
        self,
        context,
        model_input,
        params=None,
    ):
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
            self.stage2_calibrator.predict(
                stage1_scores
            )
        )

        return pd.DataFrame({
            "probability": np.asarray(
                final_scores,
                dtype=np.float64,
            )
        })


rfc_pyfunc_model = RFCModelWrapper(
    preprocessor=hpo_preprocessor,
    classifier=selected_model,
    stage2_calibrator=final_stage2_calibrator,
    selected_features=SELECTED_FEATURES,
    negative_sampling_rate=negative_sampling_rate,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate locally before logging

# COMMAND ----------

# COMMAND ----------
# Validate end-to-end PyFunc scoring

pyfunc_input_example = (
    X_validation[
        SELECTED_FEATURES
    ]
    .head(100)
    .copy()
)

pyfunc_predictions = (
    rfc_pyfunc_model.predict(
        context=None,
        model_input=pyfunc_input_example,
    )
)

manual_transformed = (
    hpo_preprocessor.transform(
        pyfunc_input_example
    )
)

manual_raw_scores = (
    selected_model.predict_proba(
        manual_transformed
    )[:, 1]
)

manual_stage1_scores = (
    correct_probabilities(
        manual_raw_scores,
        negative_sampling_rate,
    )
)

manual_final_scores = (
    final_stage2_calibrator.predict(
        manual_stage1_scores
    )
)

assert np.allclose(
    pyfunc_predictions[
        "probability"
    ].to_numpy(),
    manual_final_scores,
    rtol=1e-10,
    atol=1e-12,
)

assert pyfunc_predictions[
    "probability"
].between(
    0.0,
    1.0,
).all()

print(
    f"Validated rows: "
    f"{len(pyfunc_predictions):,}"
)
print(
    f"Probability range: "
    f"{pyfunc_predictions['probability'].min():.6f} - "
    f"{pyfunc_predictions['probability'].max():.6f}"
)
print("End-to-end PyFunc validation: PASS")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the combined model

# COMMAND ----------

# COMMAND ----------
# Log final end-to-end RFC PyFunc model

pyfunc_signature = infer_signature(
    pyfunc_input_example,
    pyfunc_predictions,
)

with mlflow.start_run(
    run_name="rfc_final_end_to_end_pyfunc"
) as pyfunc_run:

    mlflow.log_params({
        "model_type": "RFC_end_to_end_pyfunc",
        "batch_process_id": BATCH_PROCESS_ID,
        "negative_sampling_rate":
            negative_sampling_rate,
        "negative_sample_pct":
            NEGATIVE_SAMPLE_PCT,
        "selected_feature_count":
            len(SELECTED_FEATURES),
        "encoded_feature_count":
            X_train_hpo.shape[1],
        "stage1_method":
            "negative_sampling_prior_correction",
        "stage2_method":
            "isotonic",
        "random_seed":
            RANDOM_SEED,
    })

    mlflow.log_dict(
        {
            "selected_features":
                SELECTED_FEATURES,
            "scoring_order": [
                "hpo_preprocessor",
                "selected_xgboost_model",
                "stage1_negative_sampling_correction",
                "stage2_isotonic_calibration",
            ],
            "negative_sampling_rate":
                negative_sampling_rate,
            "output":
                "probability",
        },
        "model_contract/"
        "scoring_contract.json",
    )

    pyfunc_model_info = (
        mlflow.pyfunc.log_model(
            name="rfc_end_to_end_model",
            python_model=rfc_pyfunc_model,
            input_example=pyfunc_input_example,
            signature=pyfunc_signature,
        )
    )

    pyfunc_run_id = (
        pyfunc_run.info.run_id
    )

print("RFC end-to-end PyFunc logging: PASS")
print(
    f"PyFunc run ID: "
    f"{pyfunc_run_id}"
)
print(
    f"PyFunc model URI: "
    f"{pyfunc_model_info.model_uri}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Final verification
# MAGIC Then load exactly the newly logged artifact, rather than relying on the in-memory object:

# COMMAND ----------

# COMMAND ----------
# Reload and validate logged PyFunc model

loaded_rfc_model = (
    mlflow.pyfunc.load_model(
        pyfunc_model_info.model_uri
    )
)

reloaded_predictions = (
    loaded_rfc_model.predict(
        pyfunc_input_example
    )
)

assert np.allclose(
    reloaded_predictions[
        "probability"
    ].to_numpy(),
    manual_final_scores,
    rtol=1e-10,
    atol=1e-12,
)

print(
    f"Reloaded model URI: "
    f"{pyfunc_model_info.model_uri}"
)
print(
    "Reloaded PyFunc prediction "
    "comparison: PASS"
)