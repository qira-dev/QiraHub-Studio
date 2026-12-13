//! `qhs-cli` — Model Manager, CLI Runner, Native Hooks, and MCP Server (`plan/05`, Phase 6).

#![forbid(unsafe_code)]

pub mod audit;
pub mod cli;
pub mod error;
pub mod hooks;
pub mod mcp;
pub mod models;
pub mod runner;
pub mod sha256;

pub use error::{CliError, Result};
