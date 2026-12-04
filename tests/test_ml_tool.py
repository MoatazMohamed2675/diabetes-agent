import json
import pytest

from src.diabetes_agent.tools.ml_tool import predict_diabetes_risk


def get_result(glucose, blood_pressure, bmi, age):
    result = predict_diabetes_risk(
        glucose=glucose,
        blood_pressure=blood_pressure,
        bmi=bmi,
        age=age
    )

    return json.loads(result)


def test_valid_prediction():
    result = get_result(140, 80, 30, 35)

    assert result["status"] == "success"
    assert result["risk_category"] in [
        "Low Risk",
        "Moderate Risk",
        "High Risk"
    ]


def test_probability_range():
    result = get_result(140, 80, 30, 35)

    probability = result["risk_probability_percent"]

    assert 0 <= probability <= 100


def test_prediction_contains_inputs():
    result = get_result(140, 80, 30, 35)

    assert "inputs_used" in result
    assert result["inputs_used"] is not None


@pytest.mark.parametrize(
    "glucose",
    [39, 401, -10]
)
def test_invalid_glucose(glucose):
    result = get_result(glucose, 80, 30, 35)

    assert result["status"] == "error"


@pytest.mark.parametrize(
    "blood_pressure",
    [29, 201, -5]
)
def test_invalid_blood_pressure(blood_pressure):
    result = get_result(140, blood_pressure, 30, 35)

    assert result["status"] == "error"


@pytest.mark.parametrize(
    "bmi",
    [9, 81, -2]
)
def test_invalid_bmi(bmi):
    result = get_result(140, 80, bmi, 35)

    assert result["status"] == "error"


@pytest.mark.parametrize(
    "age",
    [0, 121, -5]
)
def test_invalid_age(age):
    result = get_result(140, 80, 30, age)

    assert result["status"] == "error"


@pytest.mark.parametrize(
    "inputs",
    [
        (None, 80, 30, 35),
        (140, None, 30, 35),
        (140, 80, None, 35),
        (140, 80, 30, None),
    ]
)
def test_missing_inputs(inputs):
    result = get_result(*inputs)

    assert result["status"] == "error"
