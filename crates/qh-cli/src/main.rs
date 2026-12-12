//! The `qhsub` binary.
//!
//! The command line, model manager, job runner and MCP server are built in
//! Phase 6 of `plan/05_ROADMAP_PHASES.md` (`plan/07_MCP_AND_AGENT_SPEC.md`).
//! Until then the binary identifies itself and reports the compute pool of
//! the host it runs on.

fn main() {
    println!("{}", banner());
}

/// What the binary prints: its version and the worker pool of this host.
fn banner() -> String {
    format!(
        "qhsub {}\ncompute workers: {} (one per physical core)",
        env!("CARGO_PKG_VERSION"),
        qh_core::threading::CorePool::detect().workers(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_banner_names_the_engine_and_its_pool() {
        let banner = banner();
        assert!(banner.starts_with("qhsub "), "{banner}");
        let workers = qh_core::threading::CorePool::detect().workers();
        assert!(
            banner.contains(&format!("compute workers: {workers}")),
            "{banner}"
        );
        assert!(banner.ends_with("(one per physical core)"), "{banner}");
    }
}
