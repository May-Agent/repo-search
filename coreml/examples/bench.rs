//! Per-bucket median embed latency on the Neural Engine (and optionally GPU
//! batched + ANE+GPU concurrent throughput).
//!
//! `cargo run -p repo-search-coreml --release --example bench -- <model_dir> [iterations] [--gpu]`

use std::env;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use repo_search_coreml::{ComputeUnits, CoreMlEmbedder};

fn main() {
    let mut dir = None;
    let mut iters: usize = 40;
    let mut include_gpu = false;
    for arg in env::args().skip(1) {
        if arg == "--gpu" {
            include_gpu = true;
        } else if dir.is_none() {
            dir = Some(arg);
        } else {
            iters = arg.parse().expect("iterations");
        }
    }
    let dir = dir.expect("usage: bench <model_dir> [iterations] [--gpu]");
    let mut embedder = CoreMlEmbedder::open(&dir, ComputeUnits::CpuAndNeuralEngine)
        .expect("open the ANE model directory");
    let buckets: Vec<usize> = embedder.buckets().collect();
    for &len in &buckets {
        // A full-length input routes to the `len_*` function of that bucket.
        let ids = vec![42_u32; len];
        for _ in 0..8 {
            embedder.embed_tokens(&ids).unwrap();
        }
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t = Instant::now();
            embedder.embed_tokens(&ids).unwrap();
            times.push(t.elapsed());
        }
        times.sort();
        let median = times[times.len() / 2];
        println!(
            "ANE len_{len}: median {:.2} ms ({:.1} vec/s)",
            median.as_secs_f64() * 1e3,
            1.0 / median.as_secs_f64()
        );
    }

    if !include_gpu {
        return;
    }

    let mut gpu =
        CoreMlEmbedder::open(&dir, ComputeUnits::CpuAndGpu).expect("open the GPU model directory");
    let gpu_iters = iters.clamp(4, 12);
    for &len in &buckets {
        let batch: Vec<Vec<u32>> = (0..8).map(|_| vec![42_u32; len]).collect();
        for _ in 0..3 {
            gpu.embed_tokens_batch(&batch).unwrap();
        }
        let mut times = Vec::with_capacity(gpu_iters);
        for _ in 0..gpu_iters {
            let t = Instant::now();
            gpu.embed_tokens_batch(&batch).unwrap();
            times.push(t.elapsed());
        }
        times.sort();
        let median = times[times.len() / 2];
        println!(
            "GPU batch8 len_{len}: median {:.2} ms ({:.2} ms/item, {:.1} vec/s)",
            median.as_secs_f64() * 1e3,
            median.as_secs_f64() * 1e3 / 8.0,
            8.0 / median.as_secs_f64()
        );
    }

    // Measure ANE + GPU concurrency for 5 seconds on realistic indexing mix:
    // ANE runs short (len_64 / len_128), GPU runs long (batch8 len_256 / len_512).
    for (ane_len, gpu_len) in [(64_usize, 256_usize), (128, 512), (64, 128)] {
        let stop = AtomicBool::new(false);
        let ane_count = AtomicUsize::new(0);
        let gpu_count = AtomicUsize::new(0);
        let barrier = Barrier::new(2);
        let ane_ids = vec![42_u32; ane_len];
        let gpu_batch: Vec<Vec<u32>> = (0..8).map(|_| vec![42_u32; gpu_len]).collect();
        let dur = Duration::from_secs(5);
        let elapsed = std::thread::scope(|s| {
            let ane_h = s.spawn(|| {
                barrier.wait();
                let start = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    embedder.embed_tokens(&ane_ids).unwrap();
                    ane_count.fetch_add(1, Ordering::Relaxed);
                    if start.elapsed() >= dur {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
                start.elapsed()
            });
            let gpu_h = s.spawn(|| {
                barrier.wait();
                while !stop.load(Ordering::Relaxed) {
                    gpu.embed_tokens_batch(&gpu_batch).unwrap();
                    gpu_count.fetch_add(8, Ordering::Relaxed);
                }
            });
            let e = ane_h.join().unwrap();
            gpu_h.join().unwrap();
            e
        });
        let secs = elapsed.as_secs_f64();
        let ane_n = ane_count.load(Ordering::Relaxed);
        let gpu_n = gpu_count.load(Ordering::Relaxed);
        println!(
            "CONCURRENT ANE(len_{ane_len}) + GPU(b8_len_{gpu_len}) over {secs:.2}s: \
             ANE {:.1} vec/s ({:.2} ms/item) + GPU {:.1} vec/s ({:.2} ms/item) = TOTAL {:.1} vec/s",
            ane_n as f64 / secs,
            secs * 1e3 / ane_n.max(1) as f64,
            gpu_n as f64 / secs,
            secs * 1e3 / gpu_n.max(1) as f64,
            (ane_n + gpu_n) as f64 / secs,
        );
    }
}
