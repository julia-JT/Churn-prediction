import pytest
from fastapi.testclient import TestClient
from ..main import app

client = TestClient(app)


def test_predict_valid_input():
    """Тест: корректный запрос возвращает предсказание и объяснение."""
    payload = {
        "customer_id": "C12345",
        "Tenure": 12,
        "WarehouseToHome": 5.2,
        "HourSpendOnApp": 2.3,
        "SatisfactionScore": 3,
        "NumberOfAddress": 2,
        "OrderAmountHikeFromlastYear": 10.5,
        "CouponUsed": 3,
        "OrderCount": 5,
        "DaySinceLastOrder": 45,
        "CashbackAmount": 250.0,
        "PreferredLoginDevice": "Mobile",
        "CityTier": 1,
        "PreferredPaymentMode": "Credit Card",
        "Gender": "Male",
        "NumberOfDeviceRegistered": 2,
        "PreferedOrderCat": "Grocery",
        "MaritalStatus": "Married",
        "Complain": 1,
        "is_long_inactive": 1,
        "high_spenders": 0,
        "frequent_coupon": 1,
        "orders_per_tenure": 0.42,
        "cashback_per_order": 50.0
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "customer_id" in data
    assert "churn_probability" in data
    assert "is_churn" in data
    assert "explanation" in data

    prob = data["churn_probability"]
    assert 0.0 <= prob <= 1.0

    # Проверка объяснения (SHAP)
    explanation = data["explanation"]
    assert isinstance(explanation, dict)
    assert len(explanation) > 0


def test_predict_missing_required_field():
    """Тест: отсутствие обязательного поля → ошибка 422."""
    payload = {
        "customer_id": "C12345",
        "Tenure": 12,
        # Пропущено DaySinceLastOrder — обязательное числовое поле
        "OrderCount": 5,
        "CashbackAmount": 250.0,
        "Complain": 1
        # ... остальные поля можно опустить для теста
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Unprocessable Entity


def test_predict_invalid_enum_value():
    """Тест: неверное значение категориального признака → ошибка 422."""
    payload = {
        "customer_id": "C12345",
        "Tenure": 12,
        "DaySinceLastOrder": 30,
        "OrderCount": 5,
        "CashbackAmount": 250.0,
        "Complain": 1,
        "Gender": "Alien"  # Недопустимое значение
    }

    response = client.post("/predict", json=payload)
    assert response.status  == 422


def test_predict_invalid_numeric_range():
    """Тест: отрицательное значение там, где не должно быть."""
    payload = {
        "customer_id": "C12345",
        "Tenure": -5,  # Невозможно
        "DaySinceLastOrder": 30,
        "OrderCount": 5,
        "CashbackAmount": 250.0,
        "Complain": 1
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_docs_available():
    """Тест: Swagger UI доступен."""
    response = client.get("/docs")
    assert response.status_code == 200
