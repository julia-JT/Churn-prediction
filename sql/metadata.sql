-- Реестр загруженных файлов
CREATE TABLE metadata.reestr_load_csv (
    filename TEXT PRIMARY KEY,
    load_date DATE NOT NULL,
    inserted_at TIMESTAMP DEFAULT NOW()
);
