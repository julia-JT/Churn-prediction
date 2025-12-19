-- Создание схем обязательных блоков
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
--Создание схем дополнительных блоков
--блок 4.1 offline часть
CREATE SCHEMA IF NOT EXISTS feature_store;
--блок 4.2 для отслеживания версий 
CREATE SCHEMA IF NOT EXISTS metadata;
