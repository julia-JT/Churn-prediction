-- Очистка таблиц (для переисполнения)
TRUNCATE raw.customers;
TRUNCATE cleaned.customers;
TRUNCATE features.customer_features;
TRUNCATE feature_store.customer_features;

-- Вставка engineered-признаков в features.customer_features
INSERT INTO features.customer_features (
    "CustomerID",
    "Churn",
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "SatisfactionScore",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
    "CityTier",
    "NumberOfDeviceRegistered",
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
    "Complain",

    "is_long_inactive",
    "high_spenders",
    "frequent_coupon",
    "cashback_per_order",
    "orders_per_tenure"
)
SELECT
    "CustomerID",
    "Churn",
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "SatisfactionScore",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
    "CityTier",
    "NumberOfDeviceRegistered",
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
    "Complain",

    ("DaySinceLastOrder" > 30)::INT AS "is_long_inactive",
    ("OrderAmountHikeFromlastYear" > 20)::INT AS "high_spenders",
    ("CouponUsed" > 2)::INT AS "frequent_coupon",
    "CashbackAmount" / NULLIF("OrderCount", 0) AS "cashback_per_order",
    "OrderCount"::FLOAT / NULLIF("Tenure", 0) AS "orders_per_tenure"
FROM cleaned.customers;
