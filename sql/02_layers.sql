-- Таблица raw.customers
CREATE TABLE raw.customers (
    "CustomerID" TEXT,
    "Churn" INTEGER,
    "Tenure" INTEGER,
    "WarehouseToHome" NUMERIC,
    "HourSpendOnApp" NUMERIC,
    "SatisfactionScore" INTEGER,
    "NumberOfAddress" INTEGER,
    "OrderAmountHikeFromlastYear" NUMERIC,
    "CouponUsed" INTEGER,
    "OrderCount" INTEGER,
    "DaySinceLastOrder" INTEGER,
    "CashbackAmount" NUMERIC,
    "CityTier" INTEGER,
    "NumberOfDeviceRegistered" INTEGER,
    "PreferredLoginDevice" TEXT,
    "PreferredPaymentMode" TEXT,
    "Gender" TEXT,
    "PreferedOrderCat" TEXT,
    "MaritalStatus" TEXT,
    "Complain" INTEGER
);

-- Таблица cleaned.customers
CREATE TABLE cleaned.customers (
    "CustomerID" TEXT PRIMARY KEY,
    "Churn" INTEGER,
    "Tenure" INTEGER,
    "WarehouseToHome" NUMERIC,
    "HourSpendOnApp" NUMERIC,
    "SatisfactionScore" INTEGER,
    "NumberOfAddress" INTEGER,
    "OrderAmountHikeFromlastYear" NUMERIC,
    "CouponUsed" INTEGER,
    "OrderCount" INTEGER,
    "DaySinceLastOrder" INTEGER,
    "CashbackAmount" NUMERIC,
    "CityTier" INTEGER,
    "NumberOfDeviceRegistered" INTEGER,
    "PreferredLoginDevice" TEXT,
    "PreferredPaymentMode" TEXT,
    "Gender" TEXT,
    "PreferedOrderCat" TEXT,
    "MaritalStatus" TEXT,
    "Complain" INTEGER
);

-- Таблица features.customer_features
CREATE TABLE features.customer_features (
    "CustomerID" TEXT PRIMARY KEY,
    "Churn" INTEGER,
    "Tenure" INTEGER,
    "WarehouseToHome" NUMERIC,
    "HourSpendOnApp" NUMERIC,
    "SatisfactionScore" INTEGER,
    "NumberOfAddress" INTEGER,
    "OrderAmountHikeFromlastYear" NUMERIC,
    "CouponUsed" INTEGER,
    "OrderCount" INTEGER,
    "DaySinceLastOrder" INTEGER,
    "CashbackAmount" NUMERIC,
    "CityTier" INTEGER,
    "NumberOfDeviceRegistered" INTEGER,
    "PreferredLoginDevice" TEXT,
    "PreferredPaymentMode" TEXT,
    "Gender" TEXT,
    "PreferedOrderCat" TEXT,
    "MaritalStatus" TEXT,
    "Complain" INTEGER,

    -- Engineered features (ваши актуальные!)
    "is_long_inactive" INTEGER,
    "high_spenders" INTEGER,
    "frequent_coupon" INTEGER,
    "cashback_per_order" NUMERIC,
    "orders_per_tenure" NUMERIC
);

-- Таблица feature_store.customer_features
CREATE TABLE feature_store.customer_features (
    "as_of_date" DATE NOT NULL,
    "CustomerID" TEXT PRIMARY KEY,
    "feature_timestamp" TIMESTAMP DEFAULT NOW(),

    "Tenure" INTEGER,
    "WarehouseToHome" NUMERIC,
    "HourSpendOnApp" NUMERIC,
    "SatisfactionScore" INTEGER,
    "NumberOfAddress" INTEGER,
    "OrderAmountHikeFromlastYear" NUMERIC,
    "CouponUsed" INTEGER,
    "OrderCount" INTEGER,
    "DaySinceLastOrder" INTEGER,
    "CashbackAmount" NUMERIC,
    "CityTier" INTEGER,
    "NumberOfDeviceRegistered" INTEGER,
    "PreferredLoginDevice" TEXT,
    "PreferredPaymentMode" TEXT,
    "Gender" TEXT,
    "PreferedOrderCat" TEXT,
    "MaritalStatus" TEXT,
    "Complain" INTEGER,

    "is_long_inactive" INTEGER,
    "high_spenders" INTEGER,
    "frequent_coupon" INTEGER,
    "cashback_per_order" NUMERIC,
    "orders_per_tenure" NUMERIC
);

-- Таблица метаданных
CREATE TABLE metadata.etl_log (
    "filename" TEXT,
    "loaded_at" TIMESTAMP
);
