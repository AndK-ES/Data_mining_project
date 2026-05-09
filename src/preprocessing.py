from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import OneSidedSelection
from imblearn.under_sampling import TomekLinks
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd

# Sampling
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import NearMiss


class STEPS:
    CONVERT_NA = "convert_na"
    IMPUTER = "imputador_mv"
    PREPRO = "transformador"
    CLEANER = "cleaner_ruido"
    SAMPLING = "balanceo_instancias"
    SELECTOR = "seleccion_features"
    MODEL = "clasificador"


cols_con_valores_negativos = [
    "prev_address_months_count",
    "bank_months_count",
    "current_address_months_count",
    "session_length_in_minutes",
    "velocity_6h",
]


def _step_na():
    nan_cleaner = ColumnTransformer(
        [
            (
                "convert_na_intended_balcon_amount",
                FunctionTransformer(
                    lambda x: np.where(x < -1, np.nan, x),
                    feature_names_out="one-to-one",  # Required for set_output="pandas"
                ),
                ["intended_balcon_amount"],
            ),
            (
                "convert_na_others",
                FunctionTransformer(
                    lambda x: np.where(x < 0, np.nan, x),
                    feature_names_out="one-to-one",  # Required for set_output="pandas"
                ),
                cols_con_valores_negativos,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return (STEPS.CONVERT_NA, nan_cleaner)


def _step_imputacion():
    it_imputer = IterativeImputer(
        estimator=LinearRegression(), max_iter=15, tol=1e-10, imputation_order="roman"
    )
    # Wrap imputer to skip text ('object') columns
    imputer_wrapper = ColumnTransformer(
        [("num_imputer", it_imputer, make_column_selector(dtype_include=["number"]))],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    return (STEPS.IMPUTER, imputer_wrapper)


def _step_preprocesamiento():
    return (
        STEPS.PREPRO,
        ColumnTransformer(
            [
                ("drop", "drop", ["device_fraud_count"]),
                (
                    "num",
                    StandardScaler(),
                    make_column_selector(dtype_include=["number"]),
                ),
                (
                    "cat",
                    OneHotEncoder(
                        drop="if_binary", handle_unknown="ignore", sparse_output=False
                    ),
                    make_column_selector(dtype_include=["object"]),
                ),
            ],
            verbose_feature_names_out=False,
        ),
    )


def _step_limpieza_ruido(metodo):
    if metodo == "tomek":
        return (STEPS.CLEANER, TomekLinks(sampling_strategy="majority"))
    elif metodo == "oss":
        return (
            STEPS.CLEANER,
            OneSidedSelection(sampling_strategy="majority", n_neighbors=1),
        )
    return None


def _step_seleccion_features():
    l1_base = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=0.005,  # hyperparameter
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    selector = SelectFromModel(estimator=l1_base, prefit=False)
    return (STEPS.SELECTOR, selector)


# Sampling
def _step_balanceo(metodo):
    # Option 1: Random sampling
    if metodo == "random":
        return (STEPS.SAMPLING, RandomUnderSampler(random_state=0))
    # Option 2: Informed sampling 50 / 50
    elif metodo == "nm_50_50":
        balanceo_50 = 50 / 50
        return (STEPS.SAMPLING, NearMiss(version=1, sampling_strategy=balanceo_50))
    # Option 3: Informed sampling 70 / 30
    elif metodo == "nm_70_30":
        balanceo_70 = 30 / 70
        return (STEPS.SAMPLING, NearMiss(version=1, sampling_strategy=balanceo_70))
    elif metodo == "random_70_30":
        balanceo_70 = 30 / 70
        return (
            STEPS.SAMPLING,
            RandomUnderSampler(random_state=0, sampling_strategy=balanceo_70),
        )
    return None


# --- PUBLIC API (the only function users should import) ---
def get_custom_pipeline(
    model=None,
    convert_na=True,
    imputacion=True,
    prepro=True,
    limpieza_ruido=None,  # 'tomek' or 'oss'
    balanceo=False,
    seleccion_features=False,
) -> ImbPipeline:
    """
    Builds a pipeline combining internal processing steps.
    """
    if imputacion and not convert_na:
        raise ValueError(
            "Cannot perform imputation without first converting negatives to NaN (convert_na=True)."
        )

    pasos = []

    if convert_na:
        pasos.append(_step_na())

    if imputacion:
        pasos.append(_step_imputacion())

    if prepro:
        pasos.append(_step_preprocesamiento())

    if limpieza_ruido:
        paso_ruido = _step_limpieza_ruido(limpieza_ruido)
        if paso_ruido:
            pasos.append(paso_ruido)

    if balanceo:
        paso_bal = _step_balanceo(balanceo)
        if paso_bal is not None:
            pasos.append(paso_bal)
        else:
            print(
                f"WARNING: Balancing strategy '{balanceo}' is not valid. Proceeding without balancing."
            )

    if seleccion_features:
        pasos.append(_step_seleccion_features())

    if model is not None:
        pasos.append((STEPS.MODEL, model))

    full_pipeline = ImbPipeline(pasos)
    full_pipeline.set_output(transform="pandas")

    return full_pipeline


def get_pipeline_name(
    model, convert_na, imputacion, prepro, limpieza_ruido, balanceo, seleccion_features
):
    """
    Generates a descriptive, compact pipeline name based on its configuration.
    The model name (or NoModel) appears at the end.
    """
    # 1. Collect preprocessing parts first
    parts = []

    if convert_na:
        parts.append("NA")
    if imputacion:
        parts.append("Imp")
    if prepro:
        parts.append("Prep")
    if limpieza_ruido:
        parts.append(f"Noise-{limpieza_ruido}")
    if balanceo:
        parts.append(f"Bal-{balanceo if isinstance(balanceo, str) else 'True'}")
    if seleccion_features:
        parts.append("FS")

    if isinstance(model, str):
        model_name = model  # Pass a custom name
    elif model is not None:
        model_name = type(model).__name__
    else:
        model_name = "NoModel"
    parts.append(model_name)
    return "_".join(parts)


def get_custom_pipeline_ruido_tras_balanceo(
    model=None,
    convert_na=True,
    imputacion=True,
    prepro=True,
    limpieza_ruido=None,  # 'tomek' or 'oss'
    balanceo=False,
    seleccion_features=False,
) -> ImbPipeline:
    """
    Builds a pipeline combining internal processing steps (noise removal after sampling).
    """
    if imputacion and not convert_na:
        raise ValueError(
            "Cannot perform imputation without first converting negatives to NaN (convert_na=True)."
        )

    pasos = []

    if convert_na:
        pasos.append(_step_na())

    if imputacion:
        pasos.append(_step_imputacion())

    if prepro:
        pasos.append(_step_preprocesamiento())

    paso_bal = _step_balanceo(balanceo)
    if paso_bal is not None:
        pasos.append(paso_bal)
    else:
        print(
            f"WARNING: Balancing strategy '{balanceo}' is not valid. Proceeding without balancing."
        )

    if limpieza_ruido:
        paso_ruido = _step_limpieza_ruido(limpieza_ruido)
        if paso_ruido:
            pasos.append(paso_ruido)

    if seleccion_features:
        pasos.append(_step_seleccion_features())

    if model is not None:
        pasos.append((STEPS.MODEL, model))

    full_pipeline = ImbPipeline(pasos)
    full_pipeline.set_output(transform="pandas")

    return full_pipeline


def get_pipeline_name_ruido_tras_balanceo(
    model, convert_na, imputacion, prepro, limpieza_ruido, balanceo, seleccion_features
):
    """
    Generates a descriptive, compact pipeline name based on its configuration (noise after sampling).
    The model name (or NoModel) appears at the end.
    """
    # 1. Collect preprocessing parts first
    parts = []

    if convert_na:
        parts.append("NA")
    if imputacion:
        parts.append("Imp")
    if prepro:
        parts.append("Prep")
    if balanceo:
        parts.append(f"Bal-{balanceo if isinstance(balanceo, str) else 'True'}")
    if limpieza_ruido:
        parts.append(f"Noise-{limpieza_ruido}")
    if seleccion_features:
        parts.append("FS")

    if isinstance(model, str):
        model_name = model  # Pass a custom name
    elif model is not None:
        model_name = type(model).__name__
    else:
        model_name = "NoModel"
    parts.append(model_name)

    return "_".join(parts)
