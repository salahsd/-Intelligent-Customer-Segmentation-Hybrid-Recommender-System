-- ══════════════════════════════════════════════════════════════════════
-- PostgreSQL Schema: Intelligent Customer Segmentation & Recommender
-- ══════════════════════════════════════════════════════════════════════
-- This file initializes the database with all tables needed for the
-- Olist dataset plus ML output tables.

-- ── Drop existing tables (reverse dependency order) ───────────────────

DROP TABLE IF EXISTS recommendations CASCADE;
DROP TABLE IF EXISTS customer_rfm CASCADE;
DROP TABLE IF EXISTS customer_segments CASCADE;
DROP TABLE IF EXISTS order_reviews CASCADE;
DROP TABLE IF EXISTS order_payments CASCADE;
DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS customers CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS sellers CASCADE;
DROP TABLE IF EXISTS geolocation CASCADE;
DROP TABLE IF EXISTS category_translation CASCADE;

-- ── Core Tables (from Olist Dataset) ──────────────────────────────────

CREATE TABLE customers (
    customer_id              VARCHAR(64) PRIMARY KEY,
    customer_unique_id       VARCHAR(64) NOT NULL,
    customer_zip_code_prefix INTEGER,
    customer_city            VARCHAR(128),
    customer_state           VARCHAR(4)
);

CREATE INDEX idx_customers_unique_id ON customers (customer_unique_id);
CREATE INDEX idx_customers_state ON customers (customer_state);

CREATE TABLE orders (
    order_id                       VARCHAR(64) PRIMARY KEY,
    customer_id                    VARCHAR(64) NOT NULL REFERENCES customers(customer_id),
    order_status                   VARCHAR(32),
    order_purchase_timestamp       TIMESTAMP,
    order_approved_at              TIMESTAMP,
    order_delivered_carrier_date   TIMESTAMP,
    order_delivered_customer_date  TIMESTAMP,
    order_estimated_delivery_date  TIMESTAMP
);

CREATE INDEX idx_orders_customer_id ON orders (customer_id);
CREATE INDEX idx_orders_status ON orders (order_status);
CREATE INDEX idx_orders_purchase_date ON orders (order_purchase_timestamp);

CREATE TABLE products (
    product_id                  VARCHAR(64) PRIMARY KEY,
    product_category_name       VARCHAR(128),
    product_name_lenght         INTEGER,
    product_description_lenght  INTEGER,
    product_photos_qty          INTEGER,
    product_weight_g            INTEGER,
    product_length_cm           INTEGER,
    product_height_cm           INTEGER,
    product_width_cm            INTEGER
);

CREATE INDEX idx_products_category ON products (product_category_name);

CREATE TABLE sellers (
    seller_id              VARCHAR(64) PRIMARY KEY,
    seller_zip_code_prefix INTEGER,
    seller_city            VARCHAR(128),
    seller_state           VARCHAR(4)
);

CREATE INDEX idx_sellers_state ON sellers (seller_state);

CREATE TABLE order_items (
    order_id            VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    order_item_id       INTEGER NOT NULL,
    product_id          VARCHAR(64) NOT NULL REFERENCES products(product_id),
    seller_id           VARCHAR(64) NOT NULL REFERENCES sellers(seller_id),
    shipping_limit_date TIMESTAMP,
    price               NUMERIC(10,2),
    freight_value       NUMERIC(10,2),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE INDEX idx_order_items_product ON order_items (product_id);
CREATE INDEX idx_order_items_seller ON order_items (seller_id);

CREATE TABLE order_payments (
    order_id             VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    payment_sequential   INTEGER NOT NULL,
    payment_type         VARCHAR(32),
    payment_installments INTEGER,
    payment_value        NUMERIC(10,2),
    PRIMARY KEY (order_id, payment_sequential)
);

CREATE TABLE order_reviews (
    review_id                VARCHAR(64) PRIMARY KEY,
    order_id                 VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    review_score             INTEGER,
    review_comment_title     TEXT,
    review_comment_message   TEXT,
    review_creation_date     TIMESTAMP,
    review_answer_timestamp  TIMESTAMP
);

CREATE INDEX idx_reviews_order ON order_reviews (order_id);
CREATE INDEX idx_reviews_score ON order_reviews (review_score);

CREATE TABLE geolocation (
    geolocation_zip_code_prefix INTEGER,
    geolocation_lat             NUMERIC(12,8),
    geolocation_lng             NUMERIC(12,8),
    geolocation_city            VARCHAR(128),
    geolocation_state           VARCHAR(4)
);

CREATE INDEX idx_geolocation_zip ON geolocation (geolocation_zip_code_prefix);

CREATE TABLE category_translation (
    product_category_name         VARCHAR(128) PRIMARY KEY,
    product_category_name_english VARCHAR(128)
);

-- ── ML Output Tables ──────────────────────────────────────────────────

CREATE TABLE customer_segments (
    segment_id      SERIAL PRIMARY KEY,
    segment_label   VARCHAR(64) NOT NULL,
    description     TEXT,
    customer_count  INTEGER DEFAULT 0
);

CREATE TABLE customer_rfm (
    customer_unique_id  VARCHAR(64) PRIMARY KEY,
    recency             NUMERIC(10,2),
    frequency           INTEGER,
    monetary             NUMERIC(12,2),
    avg_order_value     NUMERIC(10,2),
    avg_review_score    NUMERIC(4,2),
    preferred_payment   VARCHAR(32),
    category_diversity  INTEGER,
    rfm_r_score         INTEGER,
    rfm_f_score         INTEGER,
    rfm_m_score         INTEGER,
    segment_id          INTEGER REFERENCES customer_segments(segment_id),
    updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_rfm_segment ON customer_rfm (segment_id);

CREATE TABLE recommendations (
    id                  SERIAL PRIMARY KEY,
    customer_unique_id  VARCHAR(64) NOT NULL,
    product_id          VARCHAR(64) NOT NULL REFERENCES products(product_id),
    score               NUMERIC(6,4),
    strategy            VARCHAR(32),
    rank                INTEGER,
    generated_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_recommendations_customer ON recommendations (customer_unique_id);
