//! A fixed set of compute worker threads, one per physical core.

use std::{
    any::Any,
    ops::{Deref, DerefMut},
    panic::{AssertUnwindSafe, catch_unwind},
    thread,
};

use crate::error::{Error, Result};

/// Cache-line padded wrapper to prevent false sharing between worker threads.
///
/// Uses 128-byte alignment on Apple Silicon (`macos`/`aarch64`) and 64-byte
/// alignment elsewhere.
#[cfg_attr(all(target_os = "macos", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    repr(align(64))
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CachePadded<T>(pub T);

impl<T> CachePadded<T> {
    /// Wraps a value in cache-line padding.
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Unwraps the inner value.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// The number of physical cores available to the process, and never fewer than one.
///
/// The engine sizes every worker pool with this count: on the reference host
/// (Intel Core i5-6500) it is `4`.
pub fn physical_cores() -> usize {
    let phys = num_cpus::get_physical().max(1);
    std::thread::available_parallelism()
        .map(|n| n.get().min(phys))
        .unwrap_or(phys)
        .max(1)
}

/// A pool of worker threads, one per physical core of the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CorePool {
    workers: usize,
}

impl CorePool {
    /// The pool matching this host: [`physical_cores`] workers.
    pub fn detect() -> Self {
        Self {
            workers: physical_cores(),
        }
    }

    /// A pool with an explicit number of workers.
    pub fn with_workers(workers: usize) -> Result<Self> {
        if workers == 0 {
            return Err(Error::EmptyWorkerPool);
        }
        Ok(Self { workers })
    }

    /// The number of worker threads the pool runs jobs on.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Runs `job` once on every worker thread and returns the results in worker order.
    ///
    /// Each call receives the index of its worker, from `0` to `workers() - 1`. The
    /// threads exist for the duration of the call and are joined before it returns,
    /// so `job` may borrow from the caller. A worker that panics does not take the
    /// other workers with it: their results are still returned, and the panic of
    /// the lowest-numbered panicking worker is reported as [`Error::WorkerPanicked`].
    pub fn map<T>(&self, job: impl Fn(usize) -> T + Sync) -> Result<Vec<T>>
    where
        T: Send,
    {
        let workers = self.workers;
        let job = &job;
        thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || {
                        // A panicking worker must not take the whole scope with it.
                        catch_unwind(AssertUnwindSafe(|| job(worker)))
                            .map_err(|payload| panic_message(payload.as_ref()))
                    })
                })
                .collect();
            handles
                .into_iter()
                .enumerate()
                .map(|(worker, handle)| match handle.join() {
                    Ok(Ok(value)) => Ok(value),
                    Ok(Err(message)) => Err(Error::WorkerPanicked { worker, message }),
                    Err(payload) => Err(Error::WorkerPanicked {
                        worker,
                        message: panic_message(payload.as_ref()),
                    }),
                })
                .collect()
        })
    }
}

/// The message a panic carried, whatever its type.
fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "without a message".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use super::*;

    #[test]
    fn the_detected_pool_has_one_worker_per_physical_core() {
        let pool = CorePool::detect();
        assert_eq!(pool.workers(), physical_cores());
        assert!(pool.workers() <= num_cpus::get_physical().max(1));
        assert!(pool.workers() >= 1);
    }

    #[test]
    fn a_pool_needs_at_least_one_worker() {
        assert!(matches!(
            CorePool::with_workers(0),
            Err(Error::EmptyWorkerPool)
        ));
        assert_eq!(CorePool::with_workers(1).unwrap().workers(), 1);
    }

    #[test]
    fn every_worker_runs_the_job_once_and_results_keep_worker_order() {
        let pool = CorePool::with_workers(5).unwrap();
        let squares = pool.map(|worker| worker * worker).unwrap();
        assert_eq!(squares, [0, 1, 4, 9, 16]);
    }

    #[test]
    fn results_keep_worker_order_even_when_workers_finish_out_of_order() {
        let pool = CorePool::with_workers(4).unwrap();
        let start = Instant::now();
        // Later workers finish first, so the order cannot come from completion.
        let finished_at = pool
            .map(|worker| {
                thread::sleep(Duration::from_millis(10 * (4 - worker) as u64));
                (worker, start.elapsed())
            })
            .unwrap();

        let order: Vec<usize> = finished_at.iter().map(|(worker, _)| *worker).collect();
        assert_eq!(order, [0, 1, 2, 3]);
        assert!(finished_at[0].1 > finished_at[3].1);
    }

    #[test]
    fn a_pool_larger_than_the_host_still_runs_every_worker() {
        let pool = CorePool::with_workers(physical_cores() + 3).unwrap();
        let seen = pool.map(|worker| worker).unwrap();
        assert_eq!(seen, (0..pool.workers()).collect::<Vec<_>>());
    }

    #[test]
    fn workers_may_borrow_from_the_caller() {
        let shared = [10, 20, 30, 40];
        let pool = CorePool::with_workers(shared.len()).unwrap();
        let picked = pool.map(|worker| shared[worker] * 2).unwrap();
        assert_eq!(picked, [20, 40, 60, 80]);
    }

    #[test]
    fn a_panicking_worker_turns_into_an_error() {
        let pool = CorePool::with_workers(3).unwrap();
        let error = pool
            .map(|worker| {
                if worker == 1 {
                    panic!("worker {worker} gave up");
                }
            })
            .unwrap_err();

        assert!(
            matches!(&error, Error::WorkerPanicked { worker: 1, message } if message == "worker 1 gave up"),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn the_lowest_numbered_failing_worker_is_reported() {
        let pool = CorePool::with_workers(4).unwrap();
        let error = pool
            .map(|worker| {
                if worker >= 2 {
                    panic!("failure {worker}");
                }
            })
            .unwrap_err();

        assert!(matches!(&error, Error::WorkerPanicked { worker: 2, .. }));
    }

    #[test]
    fn a_pool_is_usable_again_after_a_failed_run() {
        let pool = CorePool::with_workers(2).unwrap();
        assert!(pool.map(|_| panic!("first run fails")).is_err());
        assert_eq!(pool.map(|worker| worker + 7).unwrap(), [7, 8]);
    }
}
