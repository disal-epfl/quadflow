use crate::real::Real;
use crate::centerline::TableIndices;
use rayon::prelude::*;

/// Run `model` on contiguous chunks of `xyzs` distributed across `num_threads` threads and return
/// the per-chunk outputs in input order (the caller concatenates them).
/// If `table_indices` is provided it is split into per-chunk copies, each passed to `model` for its
/// chunk, and the updated indices are written back in-place after all threads complete.
/// With a single thread (or a single point) `model` is called once on all of `xyzs` and the
/// original `table_indices` is passed through directly.
/// # Parameters
/// - `xyzs`: Points in space as arrays of (x, y, z) coordinates.
/// - `num_threads`: Number of threads to use. Values below 1 are treated as 1.
/// - `table_indices`: Optional warm-start indices for the centerline search, one per point.
/// - `model`: Function evaluating the model on one chunk of points with its table indices.
/// # Returns
/// - `outputs`: Vector of per-chunk model outputs, ordered like the chunks of `xyzs`.
pub fn par_chunks_with_table_indices<R, F>(
    xyzs: &[[Real; 3]],
    num_threads: usize,
    table_indices: Option<&mut TableIndices>,
    model: F,
) -> Vec<R>
where
    R: Send,
    F: Fn(&[[Real; 3]], Option<&mut TableIndices>) -> R + Sync,
{
    let n = xyzs.len();
    let num_threads = num_threads.max(1).min(n);

    if num_threads <= 1 {
        return vec![model(xyzs, table_indices)];
    }

    let chunk_size = (n + num_threads - 1) / num_threads;
    let use_idxs_as_init = table_indices.as_ref().map(|ti| ti.use_idxs_as_init).unwrap_or(false);

    // Split table_indices into per-chunk owned TableIndices (copy slice data)
    let mut chunks_idxs: Vec<Option<TableIndices>> = match &table_indices {
        None => (0..num_threads).map(|_| None).collect(),
        Some(ti) => ti.idxs
            .chunks(chunk_size)
            .map(|chunk| Some(TableIndices {
                idxs: chunk.to_vec(),
                use_idxs_as_init,
            }))
            .collect(),
    };

    // Build thread pool with the requested number of threads
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("failed to build thread pool");

    // Run each chunk in parallel
    let results: Vec<(R, Option<Vec<usize>>)> = pool.install(|| {
        xyzs.chunks(chunk_size)
            .zip(chunks_idxs.iter_mut())
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(xyz_chunk, ti_opt)| {
                let output = model(xyz_chunk, ti_opt.as_mut());
                let updated_idxs = ti_opt.as_ref().map(|ti| ti.idxs.clone());
                (output, updated_idxs)
            })
            .collect()
    });

    // Write updated indices back into table_indices
    if let Some(ti) = table_indices {
        let mut offset = 0;
        for (_, updated_idxs) in &results {
            if let Some(idxs) = updated_idxs {
                ti.idxs[offset..offset + idxs.len()].copy_from_slice(idxs);
                offset += idxs.len();
            }
        }
    }

    results.into_iter().map(|(output, _)| output).collect()
}
