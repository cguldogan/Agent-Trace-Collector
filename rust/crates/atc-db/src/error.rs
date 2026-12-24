//! Error types for the PostgreSQL storage layer.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("PostgreSQL connection pool error: {0}")]
    Pool(#[from] deadpool_postgres::PoolError),

    #[error("PostgreSQL pool build error: {0}")]
    Build(#[from] deadpool_postgres::BuildError),

    #[error("PostgreSQL query error: {0}")]
    Postgres(#[from] tokio_postgres::Error),

    #[error("JSON serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid database configuration: {0}")]
    InvalidConfig(String),

    #[error("Record not found: {0}")]
    NotFound(String),
}

pub type DbResult<T> = Result<T, DbError>;
