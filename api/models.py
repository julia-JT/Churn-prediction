# api/models.py
"""
Pydantic-модели для валидации входных и выходных данных API.
Соответствуют признакам из датасета и требованиям бизнеса.
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, Literal


class CustomerFeatures(BaseModel):
    """
    Входные признаки клиента для прогноза оттока.
    Принимаются ТОЛЬКО базовые признаки в исходном виде (как в Excel).
    Engineered-признаки рассчитываются внутри API.
    """
    CustomerID: str = Field(..., description="Уникальный идентификатор клиента")

    # Числовые признаки
    Tenure: int = Field(..., ge=0, description="Срок сотрудничества (мес)")
    WarehouseToHome: float = Field(..., ge=0.0, description="Расстояние до дома (км)")
    HourSpendOnApp: float = Field(..., ge=0.0, description="Часов в приложении")
    SatisfactionScore: int = Field(..., ge=1, le=5, description="Оценка удовлетворённости (1-5)")
    NumberOfAddress: int = Field(..., ge=1, description="Число адресов")
    OrderAmountHikeFromlastYear: float = Field(..., description="Рост заказов за год (%)")
    CouponUsed: int = Field(..., ge=0, description="Купоны за месяц")
    OrderCount: int = Field(..., ge=0, description="Число заказов")
    DaySinceLastOrder: int = Field(..., ge=0, description="Дней с последнего заказа")
    CashbackAmount: float = Field(..., ge=0.0, description="Средний кэшбэк")

    # Категориальные признаки — в исходном виде (str или Literal)
    PreferredLoginDevice: Literal["Mobile", "Computer"] = Field(..., description="Устройство входа")
    CityTier: int = Field(..., ge=1, le=3, description="Уровень города (1–3)")
    PreferredPaymentMode: Literal["Credit Card", "Debit Card", "UPI", "Cash on Delivery", "Wallet"] = Field(..., description="Способ оплаты")
    Gender: Literal["Male", "Female"] = Field(..., description="Пол")
    NumberOfDeviceRegistered: int = Field(..., ge=1, description="Число устройств")
    PreferedOrderCat: Literal["Grocery", "Mobile", "Fashion", "Laptop & Accessory", "Others"] = Field(..., description="Категория заказа")
    MaritalStatus: Literal["Married", "Single", "Divorced"] = Field(..., description="Семейное положение")

    # Бинарные признаки
    Complain: int = Field(..., ge=0, le=1, description="Была ли жалоба (0/1)")

    class Config:
        # Совместимость с Pydantic v2
        json_schema_extra = {
            "example": {
                "CustomerID": "C12345",
                "Tenure": 12,
                "WarehouseToHome": 15.5,
                "HourSpendOnApp": 2.3,
                "SatisfactionScore": 3,
                "NumberOfAddress": 2,
                "OrderAmountHikeFromlastYear": 10.5,
                "CouponUsed": 3,
                "OrderCount": 5,
                "DaySinceLastOrder": 45,
                "CashbackAmount": 250.0,
                "PreferredLoginDevice": "Mobile",
                "CityTier": 2,
                "PreferredPaymentMode": "Credit Card",
                "Gender": "Male",
                "NumberOfDeviceRegistered": 2,
                "PreferedOrderCat": "Grocery",
                "MaritalStatus": "Married",
                "Complain": 1
            }
        }


class ChurnPrediction(BaseModel):
    """
    Ответ API: предсказание оттока и его интерпретация.
    """
    churn_probability: float = Field(..., ge=0.0, le=1.0, description="Вероятность оттока")
    is_churn: bool = Field(..., description="Флаг оттока (на основе порога)")
    explanation: Dict[str, float] = Field(
        ...,
        description="SHAP-вклады признаков: {'DaySinceLastOrder': 0.32, ...}"
    )
