CREATE DATABASE IF NOT EXISTS crystal_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE crystal_db;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(190) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ps_predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    input_method ENUM('manual', 'cif') NOT NULL,
    working_ion VARCHAR(8) NOT NULL,
    charged_formula VARCHAR(160) NOT NULL,
    discharged_formula VARCHAR(160) NOT NULL,
    space_group INT NOT NULL,
    crystal_system VARCHAR(32) NOT NULL,
    cif_filename VARCHAR(255) NULL,
    predicted_voltage DOUBLE NOT NULL,
    profile_json JSON NOT NULL,
    warnings_json JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_ps_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS iot_telemetry (
    id INT AUTO_INCREMENT PRIMARY KEY,
    device_id VARCHAR(64) NOT NULL DEFAULT 'ESP32_BAT_01',
    battery_status ENUM('Normal', 'Abnormal') NOT NULL,
    voltage DOUBLE NOT NULL,
    current DOUBLE NOT NULL,
    temperature DOUBLE NOT NULL,
    soc DOUBLE NOT NULL,
    soh DOUBLE NOT NULL,
    power DOUBLE NOT NULL,
    current_status ENUM('Charging', 'Discharging', 'Idle') NOT NULL,
    remaining_time_min DOUBLE NOT NULL,
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_recorded_at (recorded_at)
);

CREATE TABLE IF NOT EXISTS iot_alerts (
    id INT AUTO_INCREMENT PRIMARY KEY,
    device_id VARCHAR(64) NOT NULL DEFAULT 'ESP32_BAT_01',
    alert_type VARCHAR(64) NOT NULL,
    severity ENUM('warning', 'critical') NOT NULL,
    message VARCHAR(255) NOT NULL,
    metric_value DOUBLE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_alert_created (created_at)
);